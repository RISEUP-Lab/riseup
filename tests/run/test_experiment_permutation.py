"""The permutation control's readings, on invented headline tables.

A permuted twin (each person's class permuted within their outer part, several draws) is read on the mean of
its draws against chance, two-sided, at 5 % shared over the experiment's tested readings, with the original
rung's permutation p-value beside it; a single draw is not read. These tests build the scored headline rows
by hand, so nothing here needs a dataset.
"""

from __future__ import annotations

import pandas as pd
import pytest

from riseup.analysis import permutation
from riseup.experiments import pipeline
from riseup.run import experiment as runner

pytest.importorskip("sklearn")


def _headline(values: dict[str, float], subset=pd.NA) -> pd.DataFrame:
    n = len(values)
    return pd.DataFrame({"analysis_id": "x", "rung": list(values), "fold": "all",
                         "task_set": pd.array([subset] * n, dtype="string"), "stratum": "all",
                         "analysis": "unmatched", "metric": "auroc", "value": list(values.values()),
                         "ci_low": float("nan"), "ci_high": float("nan")})


def test_a_control_is_read_on_its_draws_flagged_on_both_sides_never_refused():
    """The mean of the draws against 0.5, two-sided; a flag is recorded, never a refusal."""
    above = {f"c@seed{k}": 0.6 + (0.05 if k % 2 else -0.05) for k in range(20)}
    below = {f"d@seed{k}": 0.4 + (0.05 if k % 2 else -0.05) for k in range(20)}
    level = {f"e@seed{k}": 0.5 + (0.05 if k % 2 else -0.05) for k in range(20)}
    results = _headline({**above, **below, **level, "real": 0.9, "other": 0.55})
    controls = {"c": {"rungs": list(above), "originals": ["real"]}, "d": {"rungs": list(below), "originals": []},
                "e": {"rungs": list(level), "originals": ["real", "other"]}}
    readings, p_values = pipeline.read_controls(results, controls)
    by = {r["control"]: r for r in readings}
    assert (by["c"]["flagged"], by["c"]["side"]) == (True, permutation.ABOVE)
    assert (by["d"]["flagged"], by["d"]["side"]) == (True, permutation.BELOW)
    assert (by["e"]["flagged"], by["e"]["side"]) == (False, None)
    assert all(r["mark"] is None and r["n_draws"] == 20 and r["metric"] == "auroc" for r in readings)
    assert {r["analysis"] for r in readings} == {p["analysis"] for p in p_values} == {"unmatched"}
    assert [(p["rung"], p["control"], p["n_reaching"]) for p in p_values] == [
        ("real", "c", 0), ("real", "e", 0), ("other", "e", 10)]
    assert p_values[2]["p_value"] == pytest.approx(11 / 21) and p_values[2]["value"] == 0.55
    assert pipeline.read_controls(results, {}) == ([], [])


def _twenty_draws_at(t_value: float, prefix: str) -> dict[str, float]:
    """Twenty draws, half at mean + 0.05 and half at mean - 0.05, whose t against 0.5 is ``t_value``."""
    mean = 0.5 + t_value * 0.05 / 19 ** 0.5
    return {f"{prefix}@seed{k}": mean + (0.05 if k % 2 else -0.05) for k in range(20)}


def test_under_single_split_a_control_is_read_twice_at_half_the_level_and_once_under_nested_cv_at_five_percent():
    """An experiment's m tested readings are each read at 5 % / m. One
    control under single_split is read on task_select and task_evaluate, m = 2: a t of 2.2 (beyond 5 %'s 2.093,
    inside 2.5 %'s 2.433) is no longer flagged, a t of 2.5 is. Under nested_cv it is read once, m = 1, as before."""
    inside, beyond = _twenty_draws_at(2.2, "c"), _twenty_draws_at(2.5, "c")
    controls = {"c": {"rungs": list(inside), "originals": ["real"]}}
    results = pd.concat([_headline({**inside, "real": 0.7}, "task_select"),
                         _headline({**beyond, "real": 0.8}, "task_evaluate")], ignore_index=True)
    readings, p_values = pipeline.read_controls(results, controls)
    assert [(r["task_set"], r["family_size"], r["level"], r["flagged"]) for r in readings] == [
        ("task_select", 2, 0.025, False), ("task_evaluate", 2, 0.025, True)]
    assert all(r["t_critical"] == pytest.approx(2.4334402114, abs=1e-9) and r["family_level"] == 0.05
               for r in readings)
    assert readings[0]["t"] == pytest.approx(2.2) and readings[1]["side"] == permutation.ABOVE
    assert [p["p_value"] for p in p_values] == [pytest.approx(1 / 21)] * 2  # the p-value is unchanged
    (alone,), _ = pipeline.read_controls(_headline({**inside, "real": 0.7}), controls)
    assert (alone["task_set"], alone["family_size"], alone["level"], alone["flagged"]) == (None, 1, 0.05, True)
    assert alone["t_critical"] == pytest.approx(2.0930240544, abs=1e-9)


def test_the_control_line_prints_the_readings_level_and_the_family_rule(capsys):
    """The console says the level each reading is tested at and the rule it comes from, 2.5 % never rounded."""
    controls = {"c": {"rungs": list(_twenty_draws_at(2.2, "c")), "originals": []}}
    results = pd.concat([_headline(_twenty_draws_at(2.2, "c"), "task_select"),
                         _headline(_twenty_draws_at(2.5, "c"), "task_evaluate")], ignore_index=True)
    readings, _ = pipeline.read_controls(results, controls)
    for reading in readings:
        runner._print_control(reading)
    (alone,), _ = pipeline.read_controls(_headline(_twenty_draws_at(0.5, "c")), controls)
    runner._print_control(alone)
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == ("control          : c on task_select: mean unmatched AUROC 0.525 over 20 draws (sd 0.051), "
                        "t = 2.20 against ±2.433 (two-sided, 2.5 %: 5 % over the experiment's 2 readings): "
                        "not flagged"), lines[0]
    assert lines[1].startswith("CONTROL ABOVE CHANCE: c on task_evaluate: mean unmatched AUROC 0.529 over 20 draws")
    assert "t = 2.50 against ±2.433 (two-sided, 2.5 %: 5 % over the experiment's 2 readings)" in lines[1]
    assert lines[2].endswith("t = 0.50 against ±2.093 (two-sided, 5 %: the experiment's one reading): not flagged")


def test_each_scored_subset_is_read_on_its_own_and_one_draw_is_not_read():
    """Under single_split each scored subset is read apart; a single draw is not read."""
    results = pd.concat([_headline({"c": 0.9, "real": 0.7}, "task_select"),
                         _headline({"c": 0.2, "real": 0.8}, "task_evaluate")], ignore_index=True)
    readings, p_values = pipeline.read_controls(results, {"c": {"rungs": ["c"], "originals": ["real"]}})
    assert [(r["task_set"], r["mark"], r["flagged"], r["mean"]) for r in readings] == [
        ("task_select", permutation.NOT_READ, False, 0.9), ("task_evaluate", permutation.NOT_READ, False, 0.2)]
    assert [(p["task_set"], p["n_reaching"], p["p_value"]) for p in p_values] == [
        ("task_select", 1, 1.0), ("task_evaluate", 0, 0.5)]
