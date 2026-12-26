"""``riseup.run.experiment`` refuses ``majority_vote`` at planning unless the experiment states a fixed cut-off.

A vote compares each unit's score with a cut-off, which the experiment states as a fixed threshold policy
(``{"policy": "fixed", "value": ...}``). With any other policy, or none, the runner refuses the aggregation before
anything is planned, priced or fitted -- in ``--dry-run`` too -- naming the fixed form, rather than failing mid-run.
Under ``apply`` no threshold policy applies (each kept model decides by its own rule), and a vote is refused with
that reason. ``analysis.aggregate``'s own ``majority_vote``, which takes an explicit threshold, is untouched
(``tests/analysis/test_aggregate.py``); the fixed vote, run end to end, is
``tests/run/test_experiment_vote_fixed.py``.

The root is invented (``tests/models/_episodic.py``): no real participant, id or date.
"""

from __future__ import annotations

import json

import pytest

from riseup.experiments import pipeline
from riseup.models import experiment as ex
from riseup.models.io import runs
from riseup.run import experiment as runner
from tests.models import _episodic

pytest.importorskip("sklearn")

FIXED_FORM = '{"policy": "fixed", "value": <cut-off>}'


@pytest.mark.parametrize("dry_run", [True, False])
@pytest.mark.parametrize("policy, fields", [
    (None, {}),
    ({"policy": "train_prevalence"}, {}),
    ({"policy": "tuned", "objective": "youden"}, {"inner": "cv"}),
], ids=["no-policy", "train_prevalence", "tuned"])
def test_majority_vote_without_a_fixed_cut_off_is_refused_before_planning_naming_the_fixed_form(
        dry_run, policy, fields, tmp_path, capsys, monkeypatch):
    root = _episodic.write_episodic_root(tmp_path / "root")
    path = _episodic.experiment_spec(tmp_path, metrics=("auroc",), threshold_policy=policy,
                                     rungs={"dummy": {"model": "dummy_random", "seeds": [0], "sources": []}},
                                     level_aggregation={"units": "majority_vote", "blocks": "mean"}, **fields)
    planned = []
    monkeypatch.setattr(ex, "plan_experiment", lambda *a, **k: planned.append(1))
    argv = ["--data-root", str(root), "--experiment", str(path)] + (["--dry-run"] if dry_run else [])
    assert runner.main(argv) == 2
    err = capsys.readouterr().err
    assert "majority_vote" in err and FIXED_FORM in err and "mean_probability" in err
    assert not planned and not list(runs.list_runs(root))


def test_the_refusal_names_the_fixed_form_exactly():
    """The message is the public constant, formatted with the aggregation's name only."""
    message = pipeline.UNDECIDED_VOTE.format(method="majority_vote")
    assert FIXED_FORM in message and "'majority_vote'" in message


def test_under_apply_a_vote_is_refused_because_no_threshold_policy_applies(tmp_path, monkeypatch, capsys):
    """An ``apply`` experiment states no threshold policy (each kept model decides by the rule kept with it), so a
    vote is refused with that reason, never asked for a fixed policy it could not state."""
    from riseup import experiments
    from tests.models.search import _root

    root = tmp_path / "root"
    root.mkdir()
    spec_path = tmp_path / "apply.json"
    spec_path.write_text(json.dumps({
        "task": _root.TASK, "protocol": "apply", "weighting": "per_person",
        "level_aggregation": {"units": "majority_vote", "blocks": "mean"},
        "rungs": {"kept": {"kept": "ex-0123456789abcdef/boost"}},
        "metrics": {"report": ["auroc"], "threshold_policy": None}, "bootstrap": {"n": 10, "seed": 0}, "seed": 0,
    }), encoding="utf-8", newline="\n")
    prepared = []
    monkeypatch.setattr(experiments, "prepare", lambda *a, **k: prepared.append(1))
    assert runner.run(runner.get_args(["--data-root", str(root), "--experiment", str(spec_path)])) == 2
    err = capsys.readouterr().err
    assert pipeline.APPLY_NO_POLICY in err and "majority_vote" in err and FIXED_FORM not in err
    assert not prepared and list(root.iterdir()) == []


def _vote_spec(tmp_path, *, metrics, units="majority_vote", selection=None, protocol="nested_cv",
               threshold_policy=None):
    fields = {} if selection is None else {"selection": selection}
    policy = {"policy": "fixed", "value": 0.5} if threshold_policy is None else threshold_policy
    return _episodic.experiment_spec(tmp_path, metrics=metrics, threshold_policy=policy or None, protocol=protocol,
                                     rungs={"dummy": {"model": "dummy_random", "seeds": [0], "sources": []}},
                                     level_aggregation={"units": units, "blocks": "mean"}, **fields)


@pytest.mark.parametrize("metric", ["brier", "log_loss"])
def test_under_a_vote_a_metric_reading_a_probability_is_refused_before_planning(metric, tmp_path, capsys,
                                                                                monkeypatch):
    """A vote scores each session by its share of windows at the cut-off, not a probability, so the Brier score and
    the log loss, defined on probabilities, are refused at load, naming each and how to drop it."""
    root = _episodic.write_episodic_root(tmp_path / "root")
    path = _vote_spec(tmp_path, metrics=("auroc", metric))
    planned = []
    monkeypatch.setattr(ex, "plan_experiment", lambda *a, **k: planned.append(1))
    assert runner.main(["--data-root", str(root), "--experiment", str(path), "--dry-run"]) == 2
    err = capsys.readouterr().err
    assert f"[{metric!r}]" in err and "not a probability" in err and "drop them from metrics.report" in err, err
    assert not planned


def test_a_selection_metric_reading_a_probability_is_refused_under_a_vote_unless_it_reads_units(tmp_path):
    """At the session level the choice reads the vote's shares; at the unit level no vote is taken, so the Brier
    score of each window's probability may choose."""
    with pytest.raises(ValueError, match=r"\['brier'\].*drop them from selection\.metric, or") as refused:
        pipeline.load(_vote_spec(tmp_path, metrics=("auroc",), selection={"metric": "brier", "level": "participant"}))
    assert "metrics.report" not in str(refused.value), refused.value
    with pytest.raises(ValueError, match=r"drop them from metrics\.report and selection\.metric, or"):
        pipeline.load(_vote_spec(tmp_path, metrics=("auroc", "brier"),
                                 selection={"metric": "brier", "level": "participant"}))
    with pytest.raises(ValueError, match=r"drop them from metrics\.report, or"):
        pipeline.load(_vote_spec(tmp_path, metrics=("auroc", "log_loss"),
                                 selection={"metric": "auroc", "level": "participant"}))
    pipeline.load(_vote_spec(tmp_path, metrics=("auroc",), selection={"metric": "brier", "level": "unit"}))


def test_under_a_vote_the_ranking_metrics_and_those_at_the_cut_off_are_taken(tmp_path):
    pipeline.load(_vote_spec(tmp_path, metrics=("auroc", "auprc", "recall", "specificity")))


@pytest.mark.parametrize("metric", ["brier", "log_loss"])
def test_under_a_mean_the_same_probability_metrics_are_taken(metric, tmp_path):
    pipeline.load(_vote_spec(tmp_path, metrics=("auroc", "auprc", metric), units="mean_probability",
                             threshold_policy={}))


def test_under_descriptive_a_vote_is_refused_by_the_tasks_kind_never_asked_for_a_policy_it_cannot_state(
        tmp_path):
    """``descriptive`` states no threshold policy (its loader refuses one), and only a clustering task declares it, a
    kind a vote does not apply to: the vote is refused by that, never told to state the fixed form."""
    from tests.models import _parts_root as pr

    task = {**{k: v for k, v in pr.TASK.items() if k != "target_rule"}, "task": "trait_unsupervised"}
    path = tmp_path / "describe.json"
    path.write_text(json.dumps({
        "task": task, "protocol": "descriptive", "weighting": "none",
        "level_aggregation": {"units": "majority_vote", "blocks": "mean"},
        "rungs": {"dummy": {"model": "dummy_cluster", "params": {"n_clusters": 2}}},
        "metrics": {"report": ["ami", "ari", "silhouette"], "threshold_policy": None},
        "bootstrap": {"n": 20, "seed": 0}, "seed": 0}), encoding="utf-8", newline="\n")
    with pytest.raises(ValueError) as refused:
        pipeline.load(path)
    assert "majority_vote" in str(refused.value) and FIXED_FORM not in str(refused.value), str(refused.value)
