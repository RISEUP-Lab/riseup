"""An ``apply`` experiment on a root without labels: predictions only, nothing scored, nothing recorded.

The ``apply`` protocol writes each kept model's predictions under
``runs/apply-<h16>/`` and hands the experiments package no scored rows when the
root has no labels. ``pipeline.record`` then writes no experiment record and
calls no kept-model hook, and ``riseup.run.experiment`` says so and exits 0.
A plan and an outcome stand in for the protocol here; ``tests/models/test_apply.py``
exercises the whole path.

What a spec reports is checked when it is loaded, before the root is read, so a spec
naming a metric it could never compute is refused (exit 2) on a root without labels too,
where it would otherwise have written predictions and exited 0.
"""

from __future__ import annotations

import json
import types

import pandas as pd
import pytest

from riseup.experiments import pipeline
from riseup.models import schema

APPLICATIONS = ["apply-0123456789abcdef"]


def _plan(root, state="complete"):
    """An apply experiment's plan, its one job in ``state``."""
    task = types.SimpleNamespace(labelling=None, split=None, cold_in=None, anchors=None, resumes=None)
    spec = types.SimpleNamespace(protocol="apply", task=task, novelty=None, groupings=())
    return types.SimpleNamespace(spec=spec, root=root, filesystem=None, applications={}, store_configs={},
                                 embeddings={}, jobs=pd.DataFrame({"rung": ["kept"], "state": [state]}))


def _outcome():
    rows = pd.DataFrame(columns=schema.SCORED_ROW_COLUMNS).astype(schema.SCORED_ROW_DTYPES)
    return types.SimpleNamespace(rows=rows, record={"applications": list(APPLICATIONS)},
                                 jobs=pd.DataFrame({"rung": ["kept"], "state": ["complete"]}))


def _refuse(*args, **kwargs):
    raise AssertionError("nothing may be scored or recorded on a root without labels")


def test_record_returns_the_applications_and_writes_nothing(tmp_path, monkeypatch):
    from riseup.analysis.io import results as results_store
    from riseup.models import kept

    monkeypatch.setattr(pipeline, "score_and_record", _refuse)
    monkeypatch.setattr(results_store, "write_experiment", _refuse)
    monkeypatch.setattr(kept, "record_experiment", _refuse)
    scored = pipeline.record(_plan(tmp_path), _outcome())
    assert scored == {"analysis_id": None, "written_to": None, "results": None, "paired": None, "balance": None,
                      "trials": None, "ties": [], "control_readings": [], "control_flags": [],
                      "permutation_p_values": [], "applications": APPLICATIONS}
    assert not (tmp_path / "analysis").exists()


def test_an_apply_experiment_with_rows_is_scored_as_any_other(tmp_path, monkeypatch):
    """Only an apply experiment with no scored rows skips the record: rows go to score_and_record."""
    called = []
    monkeypatch.setattr(pipeline, "score_and_record", lambda plan, outcome, **kw: called.append(1) or {"x": 1})
    monkeypatch.setattr(pipeline, "experiment_id", lambda outcome: "ex-0000000000000000")
    outcome = _outcome()
    outcome.rows = pd.DataFrame({"rung": ["kept"]})
    assert pipeline.record(_plan(tmp_path), outcome) == {"x": 1}
    assert called == [1]


def test_the_runner_says_predictions_only_and_exits_0(tmp_path, monkeypatch, capsys):
    from riseup import experiments
    from riseup.run import _entry
    from riseup.run import experiment as runner

    spec_path = tmp_path / "apply.json"
    spec_path.write_text('{"protocol": "apply", "rungs": {}}', encoding="utf-8", newline="\n")
    plan = _plan(tmp_path)
    monkeypatch.setattr(experiments, "load", lambda *a, **k: plan.spec)
    monkeypatch.setattr(experiments, "prepare", lambda *a, **k: plan)
    monkeypatch.setattr(experiments, "run_rounds", lambda *a, **k: _outcome())
    monkeypatch.setattr(runner, "_print_plan", lambda *a, **k: None)
    monkeypatch.setattr(pipeline, "score_and_record", _refuse)
    reported = {}
    monkeypatch.setattr(_entry, "report", lambda **fields: reported.update(fields))
    code = runner.run(runner.get_args(["--data-root", str(tmp_path), "--experiment", str(spec_path)]))
    out = capsys.readouterr().out
    assert code == 0
    assert (f"no labels on this root: predictions only, in {APPLICATIONS}; nothing scored, no experiment recorded"
            in out)
    assert reported["applications"] == APPLICATIONS
    assert "analysis         :" not in out


def test_the_runner_reads_the_root_registered_from_its_first_fit_to_its_record(tmp_path, monkeypatch, capsys):
    """No run may write the root while the experiment fits and records; none starts while a run writes it."""
    from riseup import experiments
    from riseup.preprocessing.io import run_marker
    from riseup.run import _entry
    from riseup.run import experiment as runner

    spec_path = tmp_path / "apply.json"
    spec_path.write_text('{"protocol": "apply", "rungs": {}}', encoding="utf-8", newline="\n")
    plan = _plan(tmp_path, state="absent")
    seen = []

    def fitted(*args, **kwargs):
        seen.extend(record for _, record in run_marker.read_readers(tmp_path))
        with pytest.raises(run_marker.TablesBeingRead):
            with run_marker.hold(tmp_path, command="python -m riseup.run.windowing"):
                pass
        return _outcome()

    def recorded(*args, **kwargs):
        seen.extend(record for _, record in run_marker.read_readers(tmp_path))
        return pipeline.record(*args, **kwargs)

    monkeypatch.setattr(experiments, "load", lambda *a, **k: plan.spec)
    monkeypatch.setattr(experiments, "prepare", lambda *a, **k: plan)
    monkeypatch.setattr(experiments, "run_rounds", fitted)
    monkeypatch.setattr(experiments, "record", recorded)
    monkeypatch.setattr(runner, "_print_plan", lambda *a, **k: None)
    monkeypatch.setattr(pipeline, "score_and_record", _refuse)
    monkeypatch.setattr(_entry, "report", lambda **fields: None)
    argv = ["--data-root", str(tmp_path), "--experiment", str(spec_path)]

    with run_marker.hold(tmp_path, command="python -m riseup.run.aou --overwrite"):
        assert runner.main(argv) == _entry.EXIT_RUN_IN_PROGRESS
    assert "REFUSING TO START: Another run is writing this dataset" in capsys.readouterr().err
    assert seen == []  # nothing fitted

    assert runner.main(argv) == 0
    assert len(seen) == 2 and seen[0] == seen[1]  # one registration, from the fit to the record
    assert seen[0]["command"].startswith("python -m riseup.run.experiment")
    assert seen[0]["run_directory"] == str(tmp_path / "runs")
    # The tables, and by name what models.experiment.dataset_reads finds the plan reads: no label file, split, kept
    # model's feature set or embedding run here.
    assert seen[0]["reads"] == run_marker.parts(tables=True)
    assert not (tmp_path / run_marker.READING).exists()


def test_a_recorded_experiment_with_nothing_to_fit_answers_before_registering_and_any_other_run_registers(
        tmp_path, monkeypatch, capsys):
    """An experiment whose rounds are all there and whose record exists answers exit 3 from the run tree alone, before
    any registration, so a run writing the dataset does not turn that answer into exit 4. A rescore, an experiment not
    yet recorded and one with a round to fit read the dataset (the record's label files and split, a fit), so they
    register first, naming what they read, and are refused while a run writes it."""
    from riseup import experiments
    from riseup.analysis.io import results as results_store
    from riseup.preprocessing.io import run_marker
    from riseup.run import _entry
    from riseup.run import experiment as runner

    spec_path = tmp_path / "single.json"
    spec_path.write_text('{"protocol": "single_split", "rungs": {}}', encoding="utf-8", newline="\n")
    task = types.SimpleNamespace(labelling="zustand", split="halves", cold_in=None, anchors=None, resumes=None,
                                 class_names=())
    spec = types.SimpleNamespace(protocol="single_split", task=task, novelty=None, groupings=(), rungs=())
    plan = types.SimpleNamespace(spec=spec, root=tmp_path, filesystem=None, applications={}, embeddings={},
                                 store_configs={"classical_7d": {}},
                                 jobs=pd.DataFrame({"rung": ["mean"], "state": ["complete"], "rounds": [None]}))
    recorded, registered = [True], []

    def rounds(*args, **kwargs):
        registered.extend(record for _, record in run_marker.read_readers(tmp_path))
        return _outcome()

    def already(*args, rescore=False, **kwargs):
        if rescore or not recorded[0]:
            raise experiments.NotScored("scored here, from the label file and the split")
        raise experiments.AlreadyRecorded("ex-0123456789abcdef", _outcome(), "analysis/")

    monkeypatch.setattr(experiments, "load", lambda *a, **k: plan.spec)
    monkeypatch.setattr(experiments, "prepare", lambda *a, **k: plan)
    monkeypatch.setattr(experiments, "check_rescore", lambda *a, **k: None)
    monkeypatch.setattr(experiments, "run_rounds", rounds)
    monkeypatch.setattr(experiments, "record", already)
    monkeypatch.setattr(runner, "_print_plan", lambda *a, **k: None)
    monkeypatch.setattr(runner, "_planned_id", lambda plan: "ex-0123456789abcdef")
    monkeypatch.setattr(results_store, "experiment_exists", lambda *a, **k: recorded[0])
    monkeypatch.setattr(_entry, "report", lambda **fields: None)
    argv = ["--data-root", str(tmp_path), "--experiment", str(spec_path)]
    with run_marker.hold(tmp_path, command="python -m riseup.run.labels", writes=run_marker.parts(labels=["zustand"])):
        assert runner.main(argv) == _entry.EXIT_ALREADY_COMPLETE
        assert "is already recorded" in capsys.readouterr().err
        assert runner.main([*argv, "--rescore"]) == _entry.EXIT_RUN_IN_PROGRESS
        recorded[0] = False
        assert runner.main(argv) == _entry.EXIT_RUN_IN_PROGRESS
        recorded[0] = True
        plan.jobs.loc[:, "state"] = "absent"
        assert runner.main(argv) == _entry.EXIT_RUN_IN_PROGRESS
        assert "label file 'zustand'" in capsys.readouterr().err
    assert registered == []
    plan.jobs.loc[:, "state"] = "complete"
    assert runner.main([*argv, "--rescore"]) == 1  # registered, then scored: what it read is named
    assert [record["reads"] for record in registered] == [run_marker.parts(
        tables=True, labels=["zustand"], splits=["halves"], features=["classical_7d"])]


@pytest.mark.parametrize("protocol", ["single_split", "nested_cv"])
def test_another_protocol_with_no_rows_is_not_mistaken_for_an_application(protocol, tmp_path, monkeypatch):
    """Empty rows under a fitting protocol go on to be scored (and refused there), never silently skipped."""
    plan = _plan(tmp_path)
    plan.spec.protocol = protocol
    monkeypatch.setattr(pipeline, "experiment_id", lambda outcome: "ex-0000000000000000")
    monkeypatch.setattr(pipeline, "score_and_record", lambda *a, **k: (_ for _ in ()).throw(ValueError("no rows")))
    with pytest.raises(pipeline.NotScored):
        pipeline.record(plan, _outcome())


@pytest.mark.parametrize("report, reason", [
    (["auroc", "recall"], pipeline.APPLY_NO_POLICY),
    (["accuracy"], "balanced_accuracy"),
    (["auroc", "auroc"], "twice"),
], ids=["threshold-metric", "accuracy-alone", "named-twice"])
def test_a_spec_reporting_what_it_could_never_compute_is_refused_on_a_root_without_labels(
        tmp_path, monkeypatch, capsys, report, reason):
    from riseup import experiments
    from riseup.run import experiment as runner
    from tests.models.search import _root

    root = tmp_path / "root"
    root.mkdir()
    spec_path = tmp_path / "apply.json"
    spec_path.write_text(json.dumps({
        "task": _root.TASK, "protocol": "apply", "weighting": "per_person",
        "level_aggregation": {"units": "mean_probability", "blocks": "mean"},
        "rungs": {"kept": {"kept": "ex-0123456789abcdef/boost"}},
        "metrics": {"report": report, "threshold_policy": None}, "bootstrap": {"n": 10, "seed": 0}, "seed": 0,
    }), encoding="utf-8", newline="\n")
    monkeypatch.setattr(experiments, "prepare", _refuse)
    code = runner.run(runner.get_args(["--data-root", str(root), "--experiment", str(spec_path)]))
    assert code == 2
    assert reason in capsys.readouterr().err
    assert list(root.iterdir()) == []
