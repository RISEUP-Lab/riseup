"""The experiment runner's printout of (b) after scoring: the stratum a metric is reported in.

A prevalence-dependent metric (the Brier score, AUPRC) is reported on the representative
sample only, unless everyone scored is one: the printed headline reads it there rather
than printing an empty table. A novelty experiment's overall choice is labelled as one across
detectors, never its headline. Results here are hand-built rows of the results contract.
"""

from __future__ import annotations

import types

import pandas as pd

from riseup.models import schema
from riseup.run import experiment as runner


def _row(rung, stratum, subset, value, role="learner", choice="not_chosen"):
    return {"analysis_id": "pending", "rung": rung, "role": role, "choice": choice, "fold": "all",
            "task_set": subset, "stratum": stratum, "analysis": "unmatched", "metric": "brier", "value": value,
            "ci_low": None, "ci_high": None, "n_participants": 40, "n_positive": 10, "n_negative": 30}


def _spec(metric="brier"):
    return types.SimpleNamespace(protocol="single_split", choose_among=None,
                                 selection={"metric": metric, "level": "person"},
                                 metrics={"report": ["auroc", "brier"]})


def test_a_metric_on_the_representative_sample_is_printed_from_it(capsys):
    rows = [_row("a", "representative", s, v, choice="chosen") for s, v in (("task_select", 0.1),
                                                                             ("task_evaluate", 0.2))]
    rows += [_row("floor", "representative", s, 0.25, role="reference") for s in ("task_select", "task_evaluate")]
    results = pd.DataFrame(rows)[schema.EXPERIMENT_RESULT_COLUMNS].astype(schema.EXPERIMENT_RESULT_DTYPES)
    runner._print_choice({"overall_choice": None, "results": results}, _spec())
    out = capsys.readouterr().out
    assert "leaderboard (b)  : brier, unmatched, the representative sample, task_select / task_evaluate" in out
    assert any(line.split()[:3] == ["a", "learner", "chosen"] and line.endswith("0.100 / 0.200")
               for line in out.splitlines())
    assert any(line.split()[:2] == ["floor", "reference"] for line in out.splitlines())


def _choice(chosen="median"):
    return {"chosen": chosen, "score": 0.12, "target": {"name": "improvement_over_chance"},
            "selection_data": "task_fit+task_select", "among": ["median", "season"], "per_round": [], "says": []}


def test_a_novelty_records_overall_choice_is_labelled_as_across_detectors(capsys):
    """The overall choice of a novelty experiment is one rung over every detector; each detector's own choice is the
    one read, so the printout says so on the line itself."""
    from riseup.experiments import novelty
    from riseup.models.novelty import experiment as novelty_experiment

    spec = types.SimpleNamespace(**vars(_spec()), novelty={"refractory": 90})
    runner._print_choice({"overall_choice": _choice(), "results": None}, spec)
    line = next(x for x in capsys.readouterr().out.splitlines() if x.startswith("overall choice"))
    assert line == ("overall choice   : median (across detectors, while each detector is read on its own choice), "
                    "improvement_over_chance 0.120 on task_fit+task_select")
    # One wording, defined once (models.novelty.experiment) and imported by experiments.novelty.
    assert novelty.ACROSS_DETECTORS is novelty_experiment.ACROSS_DETECTORS
    assert f"({novelty_experiment.ACROSS_DETECTORS})" in line
    # Any other experiment's overall choice is its choice, unlabelled.
    runner._print_choice({"overall_choice": _choice(), "results": None}, _spec())
    line = next(x for x in capsys.readouterr().out.splitlines() if x.startswith("overall choice"))
    assert line == "overall choice   : median, improvement_over_chance 0.120 on task_fit+task_select"
