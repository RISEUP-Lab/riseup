"""The readings of a chosen detector by group (``analysis.novelty.groups``, ``measures.by_start_group`` and
``by_control_group``), on fictional people.

Five starts, each recorded on 1 March 2023 after a 90-day hot window (1 December 2022 to 28 February 2023), and one of
Person A's recorded on 1 December 2022 (hot from 2 September):

=======  ============  =====================  =======  ===================================
Case     Born, sex     Alarm on a hot day     Control  Control in alarm on those dates
=======  ============  =====================  =======  ===================================
A        1979, female  first start: yes       D        no
A                      second start: no       D        yes, on 10 January 2023
B        1978, female  yes                    E        no
C        1958, male    yes                    F        yes, on 20 December 2022
G        neither known no                     (none)
=======  ============  =====================  =======  ===================================

Every control is cold for all 400 days, and Person F has one more alarm, on 1 August 2022. An alarm is a daily score
of 0.95 at a threshold of 0.9 with a quiet period of one day.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from riseup.analysis.metrics import episodes
from riseup.analysis.novelty import groups, layout, measures
from tests.analysis.novelty.test_measures import ALL_COLD, N_DAYS, _detector, _layout, _row, _three_pairs

FIRST, SECOND = "2022-12-01", "2023-03-01"
SETTINGS = {"subset": "task_select", "bootstrap_n": 200, "seed": 0, "alpha": 0.05}
FIELDS = {"sex": {"column": "sex_at_birth", "groups": {"female": ["Female"], "male": ["Male"]}},
          "age": {"column": "year_of_birth", "ages": [45, 65]},
          "race": {"column": "race_code", "groups": {"White": [8527]}, "others": "everyone_else"},
          "device": {"column": "given_device", "groups": {"provided": [True]}, "others": "own"}}
PEOPLE = pd.DataFrame({
    "participant_id": pd.array(["A", "B", "C", "D", "G"], dtype="string"),
    "sex_at_birth": pd.array(["Female", "Female", "Male", "Male", None], dtype="string"),
    "year_of_birth": pd.array([1979, 1978, 1958, 1950, None], dtype="Int64"),
    "race_code": pd.array([8527, 8516, None, 8527, 8527], dtype="Int64"),
    "given_device": pd.array([True, False, None, True, False], dtype="boolean")})


def _five_starts() -> layout.Layout:
    hot = [("A", "hot", "2022-09-02", "2022-11-30", FIRST, False),
           *((p, "hot", FIRST, "2023-02-28", SECOND, False) for p in ("A", "B", "C", "G"))]
    cold = [("A", "cold", "2022-06-01", "2022-09-01", None, False),
            *((p, "cold", "2022-06-01", "2022-11-30", None, False) for p in ("B", "C", "G")),
            *((p, "cold", *ALL_COLD, None, True) for p in ("D", "E", "F"))]
    return _layout({"A": ["2022-10-15"], "B": ["2023-02-01"], "C": ["2023-01-15"], "D": ["2023-01-10"], "E": [],
                    "F": ["2022-12-20", "2022-08-01"], "G": []}, [*hot, *cold],
                   [(1, "A", FIRST, ["D"]), (2, "A", SECOND, ["D"]), (3, "B", SECOND, ["E"]), (4, "C", SECOND, ["F"])])


def _starts_of(placed: pd.DataFrame, lay: layout.Layout, grouping: str) -> dict:
    return {(p, str(a.date())): (None if pd.isna(g) else g)
            for p, a, g in zip(lay.starts["participant_id"], lay.starts["anchor"], placed[grouping])}


# --- the starts, by their case ------------------------------------------------------------------------------------

def test_a_start_is_placed_by_its_case_and_its_age_is_the_starts_year_less_the_year_of_birth():
    """Person A, born in 1979, is 43 at the start of 2022 and 44 at that of 2023; Person B, born in 1978, 45: in
    ``45 to 64``; Person C, born in 1958, 65: in ``65 and over``. Person G's sex and year of birth are missing: in no
    group of either; Person C's race and device are, and ``others`` takes them. Person D's characteristics, a
    control's, are read for no start."""
    lay = _five_starts()
    placed = groups.of_starts(lay.starts, PEOPLE, FIELDS)
    assert _starts_of(placed, lay, "sex") == {("A", FIRST): "female", ("A", SECOND): "female", ("B", SECOND): "female",
                                              ("C", SECOND): "male", ("G", SECOND): None}
    assert _starts_of(placed, lay, "age") == {("A", FIRST): "under 45", ("A", SECOND): "under 45",
                                              ("B", SECOND): "45 to 64", ("C", SECOND): "65 and over",
                                              ("G", SECOND): None}
    assert _starts_of(placed, lay, "race") == {("A", FIRST): "White", ("A", SECOND): "White",
                                               ("B", SECOND): "everyone_else", ("C", SECOND): "everyone_else",
                                               ("G", SECOND): "White"}
    assert _starts_of(placed, lay, "device") == {("A", FIRST): "provided", ("A", SECOND): "provided",
                                                 ("B", SECOND): "own", ("C", SECOND): "own", ("G", SECOND): "own"}
    assert groups.age_names([18, 45, 65]) == ("under 18", "18 to 44", "45 to 64", "65 and over")
    aged = groups.of_starts(lay.starts, PEOPLE.assign(year_of_birth=[1978, 1958, 1959, 1950, 1977]), FIELDS)
    assert _starts_of(aged, lay, "age") == {("A", FIRST): "under 45", ("A", SECOND): "45 to 64",   # 44, then 45
                                            ("B", SECOND): "65 and over", ("C", SECOND): "45 to 64",   # 65, and 64
                                            ("G", SECOND): "45 to 64"}


def test_the_hit_rate_the_chance_reference_and_the_improvement_by_group():
    """The women hold three starts, two of them hit, and one of their three controls' pseudo-episodes is in alarm:
    2/3, 1/3 and an improvement of 1/3. The one man with a sex on record is hit, and so is his pseudo-episode: 1, 1
    and 0."""
    lay = _five_starts()
    table = measures.by_start_group(lay, _detector(), groups.of_starts(lay.starts, PEOPLE, FIELDS), **SETTINGS)
    assert list(table.columns) == measures.MEASURE_COLUMNS

    def said(group: str) -> dict:
        rows = {m: _row(table, m, stratum=f"start_group={group}", budget=1.0)
                for m in ("hit_rate", "chance_reference", "improvement_over_chance")}
        return {m: (pytest.approx(row["value"]), row["n"]) for m, row in rows.items()}

    assert said("sex:female") == {"hit_rate": (2 / 3, 3), "chance_reference": (1 / 3, 3),
                                  "improvement_over_chance": (1 / 3, 3)}
    assert said("sex:male") == {"hit_rate": (1.0, 1), "chance_reference": (1.0, 1), "improvement_over_chance": (0.0, 1)}
    assert said("race:White") == {"hit_rate": (1 / 3, 3), "chance_reference": (1 / 2, 2),      # G holds no control
                                  "improvement_over_chance": (0.0, 2)}
    assert _row(table, "cases_in_group", stratum="start_group=sex:female")["value"] == 2       # A holds two of them
    left = _row(table, "starts_in_no_group", stratum="start_group=sex")
    assert (left["value"], left["n"]) == (1, 1)
    # At the strict budget only, and no conclusion anywhere.
    assert set(table["budget"].dropna()) == {1.0}
    assert not set(table["metric"]) & {"beats_chance", "above_1", "warns"}
    # One person's starts cannot vary between draws: no interval, and the row says why.
    alone = _row(table, "hit_rate", stratum="start_group=device:provided", budget=1.0)
    assert np.isnan(alone["ci_low"]) and alone["note"] == measures.FEW_GROUPS_NOTE
    # Some draws hold neither of the two women: left out of the interval, and counted.
    women = _row(table, "hit_rate", stratum="start_group=sex:female", budget=1.0)
    assert women["ci_low"] <= women["value"] <= women["ci_high"] and "are left out of the interval" in women["note"]


def test_a_group_holding_everyone_gives_the_measures_own_rows():
    lay = _five_starts()
    whole = {"everyone": {"column": "race_code", "groups": {"nobody": [1]}, "others": "all"}}
    table = measures.by_start_group(lay, _detector(), groups.of_starts(lay.starts, PEOPLE, whole), **SETTINGS)
    found = measures.read(lay, _detector(), **SETTINGS).rows
    for metric in ("hit_rate", "chance_reference", "improvement_over_chance"):
        mine, theirs = _row(table, metric, stratum="start_group=everyone:all"), _row(found, metric, budget=1.0)
        for column in ("value", "ci_low", "ci_high", "n"):
            assert mine[column] == theirs[column], (metric, column)
        empty = _row(table, metric, stratum="start_group=everyone:nobody")
        assert np.isnan(empty["value"]) and empty["n"] == 0 and empty["note"] == measures.NO_START_IN_GROUP_NOTE


def test_a_group_whose_starts_hold_no_control_has_a_hit_rate_and_no_chance_reference():
    lay = _five_starts()
    field = {"who": {"column": "race_code", "groups": {"some": [8516]}, "others": "rest"}}
    people = PEOPLE.assign(race_code=[1, 1, 1, 1, 8516])                                     # Person G alone
    table = measures.by_start_group(lay, _detector(), groups.of_starts(lay.starts, people, field), **SETTINGS)
    assert _row(table, "hit_rate", stratum="start_group=who:some")["value"] == 0.0
    chance = _row(table, "chance_reference", stratum="start_group=who:some")
    assert np.isnan(chance["value"]) and chance["note"] == measures.NO_PAIR_IN_GROUP_NOTE


def test_the_groups_columns_are_checked_and_a_value_nobody_holds_is_named():
    groups.check_columns(FIELDS, PEOPLE)
    for column, value in (("race_code", "White"), ("race_code", True), ("given_device", 1), ("sex_at_birth", 8507)):
        field = {"g": {"column": column, "groups": {"a": [value]}}}
        with pytest.raises(ValueError, match=f"start_groups 'g': the values .* participants column '{column}'"):
            groups.check_columns(field, PEOPLE)
    assert groups.unheld_values(FIELDS, PEOPLE) == {}
    misspelt = {"sex": {"column": "sex_at_birth", "groups": {"female": ["female"], "male": ["Male"]}}}
    assert groups.unheld_values(misspelt, PEOPLE) == {"sex": ["female"]}
    lay = _five_starts()
    with pytest.raises(ValueError, match="1 cases have no row of characteristics"):
        groups.of_starts(lay.starts, PEOPLE.iloc[:4], FIELDS)
    with pytest.raises(ValueError, match="some people have several"):
        groups.of_starts(lay.starts, pd.concat([PEOPLE, PEOPLE.iloc[:1]]), FIELDS)
    with pytest.raises(ValueError, match="4 rows of groups for 5 starts"):
        measures.by_start_group(lay, _detector(), groups.of_starts(lay.starts, PEOPLE, FIELDS).iloc[:4], **SETTINGS)


# --- the controls, by their care ----------------------------------------------------------------------------------

#: The year before the 180 days before each record: Person D had an antidepressant and 9 visit days in the second
#: start's, neither in the first's; sets 5 and 9 are not on this layout.
CARE = pd.DataFrame({"set_id": [1, 2, 3, 4, 5, 9], "participant_id": ["D", "D", "E", "F", "D", "Z"],
                     "antidepressant": [False, True, False, True, True, True], "visit_days": [2, 9, 4, 9, 50, 70]})
RULES = {"antidepressant": "yes_no", "visit_days": "thirds"}


def test_each_pseudo_episode_is_placed_by_its_own_year_and_a_control_by_their_earliest():
    """Person D serves both of Person A's starts, with an antidepressant in the second's year only: one pseudo-episode
    in each group, and D's false alarms with the controls without. The visit days of the four pseudo-episodes are 2, 9,
    4 and 9, so the thirds are cut at 4 and 9: 2, then 4, then the two 9s; the rows of other sets move no cut."""
    lay = _five_starts()
    placed = groups.of_pairs(lay, CARE, RULES)
    by_set = dict(zip(lay.pairs.set_id, placed.pairs["antidepressant"]))
    assert by_set == {1: "no", 2: "yes", 3: "no", 4: "yes"}
    assert dict(zip(lay.pairs.set_id, placed.pairs["visit_days"])) == {
        1: "lowest third", 2: "highest third", 3: "middle third", 4: "highest third"}
    people = dict(zip(lay.people.astype(str), placed.people["antidepressant"].astype(object)))
    assert (people["D"], people["E"], people["F"]) == ("no", "no", "yes") and pd.isna(people["A"])
    assert dict(zip(lay.people.astype(str), placed.people["visit_days"].astype(object)))["D"] == "lowest third"
    assert placed.says["visit_days"] == {"lowest third": "below 4", "middle third": "4 to below 9",
                                         "highest third": "9 or more"}


def test_the_chance_reference_and_the_controls_false_alarms_by_care():
    """Two pseudo-episodes had an antidepressant in their year, D's second and F's, and both are in alarm: a chance
    reference of 1, against 0 for the other two. Person F, the one control placed there, has two false alarms in 400
    cold days; Persons D and E one in 800."""
    table = measures.by_control_group(_five_starts(), _detector(), CARE, RULES, **SETTINGS)
    assert list(table.columns) == measures.MEASURE_COLUMNS
    years = N_DAYS / episodes.PERSON_YEAR_DAYS
    expected = {"antidepressant:yes": (1.0, 2, 2 / years, 1, 2), "antidepressant:no": (0.0, 2, 1 / (2 * years), 2, 2),
                "visit_days:lowest third": (0.0, 1, 1 / years, 1, 1),
                "visit_days:middle third": (0.0, 1, 0.0, 1, 1),
                "visit_days:highest third": (1.0, 2, 2 / years, 1, 2)}
    for group, (chance, n_starts, rate, n_controls, n_pseudo) in expected.items():
        stratum = f"control_group={group}"
        for budget in (1.0, 2.0):
            row = _row(table, "chance_reference", stratum=stratum, budget=budget)
            assert (row["value"], row["n"]) == (pytest.approx(chance), n_starts), group
            row = _row(table, "false_alarms_per_person_year", stratum=stratum, budget=budget, population="controls")
            assert (row["value"], row["n"]) == (pytest.approx(rate), n_controls), group
        assert _row(table, "pseudo_episode_controls", stratum=stratum)["value"] == n_pseudo
    assert "visit_days 4 to below 9" in _row(table, "chance_reference", budget=1.0,
                                             stratum="control_group=visit_days:middle third")["note"]
    assert _row(table, "controls_in_no_group", stratum="control_group=visit_days")["value"] == 0


def test_a_care_group_holding_every_control_gives_the_measures_own_rows():
    """With every pseudo-episode in one group, its chance reference and false alarms are the set's own, intervals
    included; the other group is empty and says so."""
    lay = _five_starts()
    table = measures.by_control_group(lay, _detector(), CARE.assign(antidepressant=True),
                                      {"antidepressant": "yes_no"}, **SETTINGS)
    found = measures.read(lay, _detector(), **SETTINGS).rows
    for metric, population in (("chance_reference", None), ("false_alarms_per_person_year", "controls")):
        for budget in (1.0, 2.0):
            mine = _row(table, metric, budget=budget, stratum="control_group=antidepressant:yes")
            theirs = _row(found, metric, budget=budget, population=population)
            for column in ("value", "ci_low", "ci_high", "n"):
                assert mine[column] == theirs[column], (metric, budget, column)
    empty = _row(table, "chance_reference", budget=1.0, stratum="control_group=antidepressant:no")
    assert np.isnan(empty["value"]) and empty["note"] == measures.NO_PAIR_IN_GROUP_NOTE
    empty = _row(table, "false_alarms_per_person_year", budget=1.0, stratum="control_group=antidepressant:no")
    assert np.isnan(empty["value"]) and empty["note"] == measures.NO_CONTROL_IN_GROUP_NOTE


def test_a_control_without_a_pseudo_episode_is_in_no_group_and_counted():
    lay = _three_pairs(d_alarms=["2022-12-20"])                                  # Person G, a control of no start here
    care = pd.DataFrame({"set_id": [1, 2], "participant_id": ["D", "F"], "antidepressant": [True, False]})
    table = measures.by_control_group(lay, _detector(), care, {"antidepressant": "yes_no"}, **SETTINGS)
    left = _row(table, "controls_in_no_group", stratum="control_group=antidepressant")
    assert (left["value"], left["n"]) == (1, 1)


def test_the_table_of_care_is_refused_never_repaired():
    lay = _five_starts()
    for care, rules, message in (
            (CARE.loc[CARE["set_id"] != 3], RULES, "1 placed pairs have no row in the table of care"),
            (pd.concat([CARE, CARE.iloc[:1]]), RULES, "two rows of one matched set and control"),
            (CARE.drop(columns="visit_days"), RULES, r"lacks the column\(s\) \['visit_days'\]"),
            (CARE.astype({"visit_days": "Int64"}).assign(visit_days=lambda f: f["visit_days"].mask(f["set_id"] == 2)),
             RULES, "no 'visit_days' for 1 placed pairs"),
            (CARE, {"visit_days": "yes_no"}, "yes_no reads true and false"),
            (CARE, {"antidepressant": "thirds"}, "thirds a number"),
            (CARE, {"visit_days": "halves"}, "one of"), (CARE, {}, "one of")):
        with pytest.raises(ValueError, match=message):
            groups.of_pairs(lay, care, rules)
    alone = _layout({"A": []}, [("A", "hot", FIRST, "2023-02-28", SECOND, False)], [(1, "A", SECOND, [])])
    with pytest.raises(ValueError, match="no start holds a placed control"):
        groups.of_pairs(alone, CARE, RULES)
