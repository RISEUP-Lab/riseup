"""A vote and a mean experiment on one root: each keeps what is its own.

The same spec twice on one root, only ``level_aggregation.units`` apart (``mean_probability``, then
``majority_vote`` at a fixed 0.5, and the other way round), with a reference rung, a table rung and a network rung:

- each records the selection scores it gets on a fresh root, whichever ran first: a vote's selection scores are
  read on each key's share of windows at the cut-off, so its scoring configuration names the vote
  (``runs.metrics_scoring``) and never finds the mean's entry or search record;
- a network's select round, whose early stopping scores its selection data, is named by the vote and its cut-off
  (``models.experiment._round_selection``), so a mean, a vote at 0.3 and a vote at 0.5 fit three rounds; a table
  rung's round, which reads neither, stays shared, and a mean's round hashes what it did before;
- the round both keep for the table rung is said by each experiment's own rule (``readers.kept_records``);
- explaining the kept model by permutation importance is refused for the vote experiment, which would score each
  shuffle by a vote without its cut-off, and planned for the mean experiment, from the same round;
- an ``apply`` experiment (which states no policy, so scores by a mean) refuses the vote's kept model and takes the
  mean's.

The root is invented (``tests/models/_episodic.py``): no real participant, id or date.
"""

from __future__ import annotations

import json

import pytest

from riseup.experiments import pipeline
from riseup.run import experiment as runner
from tests.models import _episodic

pytest.importorskip("sklearn")
pytest.importorskip("torch")

RUNGS = {
    "dummy": {"model": "dummy_random", "seeds": [0], "sources": []},
    "demographics": {"model": "hgb", "params": {"max_iter": 20, "early_stopping": False},
                     "sources": ["demographics[age=age,sex=sex]"]},
    "mlp": {"model": "mlp", "params": {"max_epochs": 4, "batch_size": 16}, "channels": ["steps", "hr_avg"]},
}
METRICS = ("auroc", "recall", "specificity")
MEAN, VOTE = "mean_probability", "majority_vote"
ORDERS = {"mean_then_vote": (MEAN, VOTE), "vote_then_mean": (VOTE, MEAN)}


def _spec(tmp, units: str, *, cut: float = 0.5):
    return _episodic.experiment_spec(tmp, rungs=RUNGS, metrics=METRICS, name=f"{units}-{cut}.json",
                                     threshold_policy={"policy": "fixed", "value": cut},
                                     level_aggregation={"units": units, "blocks": "mean"})


def _run(root, path) -> dict:
    seen = {}
    real = pipeline.score_and_record

    def keep(plan, outcome, **kw):
        seen["scored"] = real(plan, outcome, **kw)
        return seen["scored"]

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(pipeline, "score_and_record", keep)
        assert runner.main(["--data-root", str(root), "--experiment", str(path), "--device", "cpu"]) == 0
    analysis_id = seen["scored"]["analysis_id"]
    record = json.loads((root / "analysis" / analysis_id / "record.json").read_text(encoding="utf-8"))
    scores = {rung: [r["score"] for r in body["rounds"]] for rung, body in record["overall_choice"]["rungs"].items()}
    return {"analysis_id": analysis_id, "record": record, "scores": scores}


@pytest.fixture(scope="module")
def pair(tmp_path_factory):
    """Per order, a fresh root and the two experiments run on it in that order."""
    out = {}
    for order, units in ORDERS.items():
        tmp = tmp_path_factory.mktemp(order)
        root = _episodic.write_episodic_root(tmp / "root")
        out[order] = {"root": root, "tmp": tmp, **{u: _run(root, _spec(tmp, u)) for u in units}}
    return out


def _same(a: dict, b: dict) -> bool:
    return a.keys() == b.keys() and all(
        len(a[k]) == len(b[k]) and all(x == pytest.approx(y, abs=1e-12) for x, y in zip(a[k], b[k])) for k in a)


def test_on_one_root_each_experiment_records_the_selection_scores_it_gets_on_a_fresh_one(pair):
    fresh_mean = pair["mean_then_vote"][MEAN]["scores"]
    fresh_vote = pair["vote_then_mean"][VOTE]["scores"]
    assert not _same(fresh_mean, fresh_vote)  # the two read their selection data apart
    assert _same(pair["mean_then_vote"][VOTE]["scores"], fresh_vote)
    assert _same(pair["vote_then_mean"][MEAN]["scores"], fresh_mean)


def test_a_networks_select_round_is_named_by_the_vote_and_its_cut_off(pair):
    from riseup import experiments

    root, tmp = pair["mean_then_vote"]["root"], pair["mean_then_vote"]["tmp"]
    plans = {(units, cut): experiments.prepare(root, experiments.load(_spec(tmp, units, cut=cut)))
             for units, cut in ((MEAN, 0.5), (VOTE, 0.3), (VOTE, 0.5))}

    def ids(plan, rung):
        jobs = plan.jobs.loc[(plan.jobs["rung"] == rung) & plan.jobs["run_id"].notna()]
        assert len(jobs)
        return set(jobs["run_id"])

    networks = [ids(plan, "mlp") for plan in plans.values()]
    assert all(not (a & b) for i, a in enumerate(networks) for b in networks[i + 1:])
    for rung in ("dummy@seed0", "demographics"):  # a table rung's fit reads no vote: one round for all three
        assert len({frozenset(ids(plan, rung)) for plan in plans.values()}) == 1
    # A mean's network round hashes the target and level alone, as before the vote was offered: no id moves.
    mean = plans[(MEAN, 0.5)]
    assert {json.dumps(spec.selection, sort_keys=True) for (rung, _), spec in mean.run_specs.items()
            if rung == "mlp"} == {json.dumps({"level": "participant", "metric": "auroc"}, sort_keys=True)}
    assert {json.dumps(spec.selection, sort_keys=True) for (rung, _), spec in plans[(VOTE, 0.3)].run_specs.items()
            if rung == "mlp"} == {json.dumps({"aggregation": VOTE, "level": "participant", "metric": "auroc",
                                              "threshold": 0.3}, sort_keys=True)}


@pytest.mark.parametrize("order", list(ORDERS))
def test_the_round_both_keep_is_said_by_each_experiments_own_rule(pair, order):
    from riseup.experiments import readers
    from riseup.viz.views import results as results_view

    root = pair[order]["root"]
    rounds = {u: pair[order][u]["record"]["kept"]["demographics"]["round"] for u in (MEAN, VOTE)}
    assert rounds[MEAN] == rounds[VOTE]  # one round, kept by both
    for units in (MEAN, VOTE):
        kept = readers.kept_records(root, pair[order][units]["analysis_id"])["demographics"]
        assert kept["decision_rule"]["aggregation"] == units
        words = results_view.kept_words(kept, positive="unwell")
        assert ("a vote of its windows" in words) == (units == VOTE)
        assert ("the mean of its windows' probabilities" in words) == (units == MEAN)


def test_permutation_importance_of_the_kept_vote_model_is_refused_and_the_means_is_planned(pair, capsys):
    from riseup.run import explain

    root = pair["mean_then_vote"]["root"]
    vote, mean = (pair["mean_then_vote"][u]["analysis_id"] for u in (VOTE, MEAN))
    for dry_run in (["--dry-run"], []):
        code = explain.main(["--data-root", str(root), "--kept", f"{vote}/demographics", "--device", "cpu", *dry_run])
        err = capsys.readouterr().err
        assert code == 1 and "REFUSED:" in err and "not built yet for permutation importance" in err, err
        assert "--methods" in err and "permutation" not in err.split("--methods", 1)[1].split(")")[0]
    assert explain.main(["--data-root", str(root), "--kept", f"{mean}/demographics", "--dry-run"]) == 0


@pytest.mark.parametrize(("level", "refused"), [("person", True), ("participant", True), ("session", True),
                                                ("unit", False)])
def test_permutation_importance_is_refused_under_a_vote_only_where_its_scores_take_the_vote(level, refused):
    """At the unit level each row is scored as it is and no vote is taken (as a vote experiment may choose there),
    so permutation importance scored at that level is planned; at every other level it is refused."""
    import types

    from riseup.models.explain import ExplainRefused
    from riseup.run import explain

    scoring = types.SimpleNamespace(aggregation=VOTE, level=level)
    planned = types.SimpleNamespace(methods=("permutation", "shap"), scoring=scoring)
    if refused:
        with pytest.raises(ExplainRefused, match="permutation importance"):
            explain._refuse_vote_importance(planned)
    else:
        explain._refuse_vote_importance(planned)


def test_an_apply_experiment_refuses_the_kept_vote_model_and_takes_the_means(pair, capsys):
    root, tmp = pair["vote_then_mean"]["root"], pair["vote_then_mean"]["tmp"]

    def apply_spec(analysis_id):
        path = tmp / f"apply-{analysis_id}.json"
        path.write_text(json.dumps({
            "task": _episodic.TASK, "protocol": "apply", "weighting": "per_person",
            "level_aggregation": {"units": MEAN, "blocks": "mean"},
            "rungs": {"kept": {"kept": f"{analysis_id}/demographics"}},
            "metrics": {"report": ["auroc"], "threshold_policy": None}, "bootstrap": {"n": 10, "seed": 0},
            "seed": 0}), encoding="utf-8", newline="\n")
        return path

    vote, mean = (pair["vote_then_mean"][u]["analysis_id"] for u in (VOTE, MEAN))
    code = runner.main(["--data-root", str(root), "--experiment", str(apply_spec(vote)), "--dry-run"])
    err = capsys.readouterr().err
    assert code != 0 and f"'{VOTE}'" in err and f"'{MEAN}'" in err and "riseup.run.apply" in err, err
    assert runner.main(["--data-root", str(root), "--experiment", str(apply_spec(mean)), "--dry-run"]) == 0
