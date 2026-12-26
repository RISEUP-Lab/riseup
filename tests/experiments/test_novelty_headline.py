"""A novelty record's headline and the runner's printout read the measures over the whole start set.

The measures' ``stratum`` rows (the spread's deciles, the valid-days pairs) and ``lead_days`` rows (the lead-time
curves) are readings of part of the experiment, so leaderboard (b) (``experiments.novelty._headline``) and the
printout (``run.experiment._print_novelty_results``) leave them out; each budget is read, the secondary budgets
after the condition's own, named.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from riseup.analysis.novelty import measures, readings
from riseup.experiments import novelty
from riseup.run import experiment as runner
from tests.analysis.novelty.test_measures import _detector, _person_a_and_d, _three_pairs


def _table():
    lay = _three_pairs(a_alarms=["2023-02-10"], g_alarms=["2022-08-01"])
    return measures.read(lay, _detector(), subset="task_select", bootstrap_n=20, seed=0, alpha=0.05, main=True).rows


#: What the runner is given of an experiment whose main detector is the one rung read here.
MAIN = {"detector": "idiographic", "rung": "median"}


def test_the_headline_reads_only_the_scored_measures_over_the_whole_start_set():
    table = _table()
    assert table["stratum"].notna().any() and table["lead_days"].notna().any()
    headline = novelty._headline(table)
    assert headline["stratum"].isna().all() and headline["lead_days"].isna().all()
    assert set(headline["metric"]) <= set(novelty.SCORED)
    assert {"improvement_over_chance", "hit_rate", "chance_reference", "false_alarms_per_person_year"} <= set(
        headline["metric"])
    assert set(headline["budget"]) == {1.0, 2.0}
    rates = headline.loc[headline["metric"] == "false_alarms_per_person_year"]
    assert set(rates["population"]) == {"controls"}
    gain = headline.loc[(headline["metric"] == "improvement_over_chance") & (headline["budget"] == 1.0)]
    assert gain["value"].tolist() == [0.5]


def test_leaderboard_b_puts_the_strict_budget_under_all_and_the_lenient_under_its_budget():
    class _Lay:
        n_people = 5
        has_start = np.array([True, True, False, False, False])

    rows = novelty._results_rows(_table(), rung="median", mark=("detector", "chosen"), lay=_Lay(), n_cold_people=3,
                                 budget=1.0)
    assert {r["stratum"] for r in rows} == {"all", "budget=2"}
    assert all(r["metric"] in novelty.SCORED for r in rows)


def test_the_printout_reads_the_improvement_at_each_budget(capsys):
    runner._print_novelty_results({"evaluate": {"sealed": True},
                                   "novelty": {"measures": _table().assign(rung="median")}})
    lines = [text for text in capsys.readouterr().out.splitlines() if text.startswith("  median")]
    assert len(lines) == 2
    assert "at 1: 0.500 [" in lines[0] and "hit 0.500, chance 0.000" in lines[0]
    assert "at 2: 0.500 [" in lines[1]


def test_the_printout_says_why_an_improvement_has_no_interval(capsys):
    # Person A alone: one linked group, so no interval, and the note beside the improvement instead of a silent "nan".
    table = measures.read(_person_a_and_d(["2023-02-10"], []), _detector(), subset="task_select", bootstrap_n=20,
                          seed=0, alpha=0.05).rows
    runner._print_novelty_results({"evaluate": {"sealed": True}, "novelty": {"measures": table.assign(rung="median")}})
    lines = [text for text in capsys.readouterr().out.splitlines() if text.startswith("  median")]
    assert len(lines) == 2 and all(measures.FEW_GROUPS_NOTE in line for line in lines)
    runner._print_novelty_results({"evaluate": {"sealed": True},
                                   "novelty": {"measures": _table().assign(rung="median")}})
    assert measures.FEW_GROUPS_NOTE not in capsys.readouterr().out


def _with(table, budget, **values):
    """``table`` with the whole-set rows of ``budget`` set: each metric to ``(value, ci_low, ci_high)`` or a value."""
    out = table.copy()
    whole = out["stratum"].isna() & out["lead_days"].isna() & (out["budget"] == budget)
    for metric, given in values.items():
        value, low, high = given if isinstance(given, tuple) else (given, float("nan"), float("nan"))
        at = whole & (out["metric"] == metric)
        assert at.sum() == 1, metric
        out.loc[at, ["value", "ci_low", "ci_high", "note"]] = [value, low, high, None]
    return out


def _lines(capsys, table, subset):
    runner._print_novelty_results({"evaluate": {"sealed": subset != "task_evaluate"}, "main_detector": MAIN,
                                   "novelty": {"measures": table.assign(rung="median", task_set=subset)}})
    return [text for text in capsys.readouterr().out.splitlines() if text.startswith("  median")]


def test_the_printout_says_warns_only_where_both_references_are_beaten_on_the_evaluation_set(capsys):
    """The main detector warns only where the improvement over chance lies above 0 and the within-person reference above
    1, both at the strict budget on the evaluation set; one of the two is no warning, and the line says so. The lenient
    budget's line says where its intervals lie and concludes nothing, though both clear their lines; on the data that
    chose the detector each line cleared is marked in-sample and nothing is concluded."""
    table = _with(_table(), 1.0, beats_chance=1.0, above_1=1.0, warns=1.0, within_person_ratio=(2.0, 1.2, 3.1))
    table = _with(table, 2.0, beats_chance=1.0, above_1=1.0, within_person_ratio=(1.5, 1.1, 1.9))
    strict, lenient = _lines(capsys, table, "task_evaluate")
    assert "at 1: 0.500 [" in strict and " above 0; within-person 2.000 [1.200, 3.100] above 1; warns" in strict
    assert "hit 0.500, chance 0.000" in strict
    assert " above 0; within-person 1.500 [1.100, 1.900] above 1; hit" in lenient and "warn" not in lenient
    # The within-person reference above 1 without the improvement above 0: no warning.
    only_ratio = _with(table, 1.0, beats_chance=0.0, warns=0.0)
    strict, _ = _lines(capsys, only_ratio, "task_evaluate")
    assert "above 0" not in strict and "within-person 2.000 [1.200, 3.100] above 1; does not warn" in strict
    # The development set: the in-sample words, and never a conclusion.
    strict, lenient = _lines(capsys, table, "task_select")
    assert " above zero in-sample (chosen here); within-person 2.000 [1.200, 3.100] above 1 in-sample; hit" in strict
    assert "warn" not in strict + lenient


def test_an_experiment_naming_no_main_detector_gives_both_references_and_draws_no_conclusion(capsys):
    """Without a main detector the record holds no ``warns`` row: each line gives both references with their intervals,
    and the summary says that none is named. With one, it names it, its chosen rung and where its verdict is read."""
    lay = _three_pairs(a_alarms=["2023-02-10"], g_alarms=["2022-08-01"])
    table = measures.read(lay, _detector(), subset="task_evaluate", bootstrap_n=20, seed=0, alpha=0.05).rows
    table = _with(table, 1.0, beats_chance=1.0, above_1=1.0, within_person_ratio=(2.0, 1.2, 3.1))
    scored = {"evaluate": {"sealed": False, "unsealed_at": "now"}, "novelty": {"measures": table.assign(rung="median")}}
    runner._print_novelty_results({**scored, "main_detector": None})
    out = capsys.readouterr().out
    assert ("main detector    : none among the rungs run (the experiment's main_detector field names none, or --rungs "
            "left some of its rungs out): both references are given with their intervals, and no conclusion is drawn"
            ) in out
    (strict, _) = [text for text in out.splitlines() if text.startswith("  median")]
    assert " above 0; within-person 2.000 [1.200, 3.100] above 1; hit" in strict and "warn" not in strict
    runner._print_novelty_results({**scored, "main_detector": MAIN})
    assert "main detector    : idiographic: rung median; it warns where" in capsys.readouterr().out
    runner._print_novelty_results({**scored, "main_detector": {"detector": "comparator", "rung": None}})
    assert "main detector    : comparator: none of its rungs competes, so no conclusion" in capsys.readouterr().out


def test_the_printout_gives_the_controls_by_their_care_and_concludes_nothing(capsys):
    """Persons D and F are the controls of the two starts, D's false alarm in the group without a treatment; Person G,
    a control of no start here, is in no group and counted. The headline holds none of it."""
    lay = _three_pairs(a_alarms=["2023-02-10"], d_alarms=["2022-12-20"])
    whole = measures.read(lay, _detector(), subset="task_evaluate", bootstrap_n=20, seed=0, alpha=0.05).rows
    care = pd.DataFrame({"set_id": [1, 2], "participant_id": ["D", "F"], "treated": [False, True]})
    rows = measures.by_control_group(lay, _detector(), care, {"treated": "yes_no"}, subset="task_evaluate",
                                     bootstrap_n=20, seed=0, alpha=0.05)
    table = pd.concat([whole, rows], ignore_index=True)
    assert len(novelty._headline(table)) == len(novelty._headline(whole))
    scored = {"evaluate": {"sealed": False, "unsealed_at": "now"}, "main_detector": MAIN}
    runner._print_novelty_results({**scored, "novelty": {"measures": table.assign(rung="median")}})
    out = capsys.readouterr().out
    assert "controls by care : rung median on the evaluation set" in out and "(no conclusion)" in out
    assert "treated:yes                  pseudo-episodes of 1 controls\n" in out
    assert out.count("    at 1: chance ") == 2 and "false alarms 0.000 [" in out
    assert "treated                      1 controls have no pseudo-episode here" in out
    runner._print_novelty_results({**scored, "novelty": {"measures": whole.assign(rung="median")}})
    assert "controls by care" not in capsys.readouterr().out


def test_the_printout_describes_the_main_detector_by_group_and_concludes_nothing(capsys):
    """Each group's starts, the people they are of and its three measures, with the starts in no group counted; the
    headline and leaderboard (b) hold none of it, and without the groups' rows nothing is printed of them."""
    lay = _three_pairs(a_alarms=["2023-02-10"], g_alarms=["2022-08-01"])
    whole = measures.read(lay, _detector(), subset="task_evaluate", bootstrap_n=20, seed=0, alpha=0.05).rows
    placed = pd.DataFrame({"sex": pd.Categorical(["female", None], categories=["female", "male"])})
    table = pd.concat([whole, measures.by_start_group(lay, _detector(), placed, subset="task_evaluate", bootstrap_n=20,
                                                      seed=0, alpha=0.05)], ignore_index=True)
    assert len(novelty._headline(table)) == len(novelty._headline(whole))
    scored = {"evaluate": {"sealed": False, "unsealed_at": "now"}, "main_detector": MAIN}
    runner._print_novelty_results({**scored, "novelty": {"measures": table.assign(rung="median")}})
    out = capsys.readouterr().out
    assert "by group         : rung median at the strict budget on the evaluation set" in out
    assert "(a description, no conclusion)" in out
    (female,) = [text for text in out.splitlines() if text.startswith("  sex:female")]
    assert "1 starts of 1 people: hit 1.000 [" in female and "chance 0.000 [" in female
    (male,) = [text for text in out.splitlines() if text.startswith("  sex:male")]
    assert "0 starts of 0 people" in male
    assert "1 starts are in none of its groups" in out
    runner._print_novelty_results({**scored, "novelty": {"measures": whole.assign(rung="median")}})
    assert "by group" not in capsys.readouterr().out


def test_the_printout_says_where_a_budget_was_not_kept_and_what_the_curve_gives_at_it(capsys):
    """A rate whose whole interval lies above the budget on the evaluation set: the line says that the budget was not
    kept, with the hit rate and the chance reference at the budget. Every line gives the rate with its interval."""
    table = _table()
    rows = table.loc[(table["metric"] == "hit_rate") & table["stratum"].isna()].iloc[[0]]
    extra = [rows.assign(metric="budget_not_kept", value=1.0, population="controls", ci_low=np.nan, ci_high=np.nan),
             rows.assign(value=0.25, stratum=measures.CURVE_AT_BUDGET),
             rows.assign(metric="chance_reference", value=0.125, stratum=measures.CURVE_AT_BUDGET),
             rows.assign(metric="budget_not_kept", value=0.0, population="controls", budget=2.0)]
    strict, lenient = _lines(capsys, pd.concat([table, *extra], ignore_index=True), "task_evaluate")
    assert strict.endswith("; the budget was not kept: at 1, off the curve, hit 0.250, chance 0.125")
    assert "not kept" not in lenient
    rate = table.loc[(table["metric"] == "false_alarms_per_person_year") & (table["population"] == "controls")
                     & table["stratum"].isna() & (table["budget"] == 2.0)].iloc[0]
    assert lenient.endswith(f"; false alarms {rate['value']:.3f} [{rate['ci_low']:.3f}, {rate['ci_high']:.3f}]")


def test_the_printout_says_warns_from_the_records_warns_row(capsys):
    """The conclusion is the record's ``warns`` row, defined once in ``analysis.novelty.measures``: the printout
    reads it and never combines ``beats_chance`` and ``above_1`` again, so both at 1 beside a ``warns`` of 0 print that
    it does not warn, and a record without the row prints no conclusion."""
    table = _with(_table(), 1.0, beats_chance=1.0, above_1=1.0, warns=1.0, within_person_ratio=(2.0, 1.2, 3.1))
    strict, _ = _lines(capsys, table, "task_evaluate")
    assert "; warns (beats both references);" in strict
    strict, _ = _lines(capsys, _with(table, 1.0, warns=0.0), "task_evaluate")
    assert " above 0;" in strict and " above 1; does not warn" in strict and "; warns" not in strict
    strict, _ = _lines(capsys, table.loc[table["metric"] != "warns"], "task_evaluate")
    assert "warn" not in strict


def test_the_printout_says_why_the_within_person_reference_has_no_interval(capsys):
    # Person A alone: one linked group, so neither reference has an interval, and each says why beside its value.
    table = measures.read(_person_a_and_d(["2023-02-10"], []), _detector(), subset="task_evaluate", bootstrap_n=20,
                          seed=0, alpha=0.05).rows
    for line in _lines(capsys, table, "task_evaluate"):
        gain, ratio = line.split("; within-person ")
        assert measures.FEW_GROUPS_NOTE in gain and measures.FEW_GROUPS_NOTE in ratio.split("; hit")[0]
        assert "warns" not in line


def _secondary_table():
    """The measures of a detector read at the strict budget 1, a secondary budget 0.5 and the lenient 2, the
    secondary's rows written between the condition's own."""
    det = readings.Detector(configuration=_detector().configuration, threshold=0.9, quiet_period=1, budget=1.0,
                            grid=np.array([0.9]), secondary={0.5: 0.9, 2.0: 0.9})
    lay = _three_pairs(a_alarms=["2023-02-10"], g_alarms=["2022-08-01"])
    return measures.read(lay, det, subset="task_select", bootstrap_n=20, seed=0, alpha=0.05).rows


def test_the_printout_puts_the_secondary_budgets_after_the_conditions_own_and_names_them(capsys):
    budget = {"strict": 1.0, "lenient": 2.0, "secondary": {"other_strict": 0.5}}
    runner._print_novelty_results({"evaluate": {"sealed": True},
                                   "novelty": {"measures": _secondary_table().assign(rung="median")}}, budget=budget)
    out = capsys.readouterr().out
    lines = [text for text in out.splitlines() if text.startswith("  median")]
    assert len(lines) == 3
    assert "at 1: 0.500 [" in lines[0] and "at 2: 0.500 [" in lines[1]
    assert "at 0.5 (secondary: other_strict): 0.500 [" in lines[2]
    assert "the secondary budgets after the condition's own" in out
    # Without the experiment's budget field nothing is marked, and each budget is printed in the rows' order.
    runner._print_novelty_results({"evaluate": {"sealed": True},
                                   "novelty": {"measures": _secondary_table().assign(rung="median")}})
    plain = [text for text in capsys.readouterr().out.splitlines() if text.startswith("  median")]
    assert [line.split(":")[0].split()[-1] for line in plain] == ["1", "0.5", "2"]
    assert not any("secondary" in line for line in plain)


def test_leaderboard_b_puts_each_secondary_budget_under_its_budget():
    class _Lay:
        n_people = 5
        has_start = np.array([True, True, False, False, False])

    rows = novelty._results_rows(_secondary_table(), rung="median", mark=("detector", "chosen"), lay=_Lay(),
                                 n_cold_people=3, budget=1.0)
    assert {r["stratum"] for r in rows} == {"all", "budget=0.5", "budget=2"}
