"""A novelty record's headline and the runner's printout read the measures over the whole start set.

The measures' ``stratum`` rows (the spread's deciles, the valid-days pairs) and ``lead_days`` rows (the lead-time
curves) are readings of part of the experiment, so leaderboard (b) (``experiments.novelty._headline``) and the
printout (``run.experiment._print_novelty_results``) leave them out; each budget is read.
"""

from __future__ import annotations

import numpy as np

from riseup.analysis.novelty import measures
from riseup.experiments import novelty
from riseup.run import experiment as runner
from tests.analysis.novelty.test_measures import _detector, _person_a_and_d, _three_pairs


def _table():
    lay = _three_pairs(a_alarms=["2023-02-10"], g_alarms=["2022-08-01"])
    return measures.read(lay, _detector(), subset="task_select", bootstrap_n=20, seed=0, alpha=0.05).rows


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
