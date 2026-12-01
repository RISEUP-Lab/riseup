"""An ``apply`` experiment on a root without labels: predictions only, nothing scored, nothing recorded.

The ``apply`` protocol writes each kept model's predictions under
``runs/apply-<h16>/`` and hands the experiments package no scored rows when the
root has no labels. ``pipeline.record`` then writes no experiment record and
calls no kept-model hook, and ``riseup.run.experiment`` says so and exits 0.
A plan and an outcome stand in for the protocol here; ``tests/models/test_apply.py``
exercises the whole path.
"""

from __future__ import annotations

import types

import pandas as pd
import pytest

from riseup.experiments import pipeline
from riseup.models import schema

APPLICATIONS = ["apply-0123456789abcdef"]


def _plan(root):
    spec = types.SimpleNamespace(protocol="apply")
    return types.SimpleNamespace(spec=spec, root=root, filesystem=None,
                                 jobs=pd.DataFrame({"rung": ["kept"], "state": ["complete"]}))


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


@pytest.mark.parametrize("protocol", ["single_split", "nested_cv"])
def test_another_protocol_with_no_rows_is_not_mistaken_for_an_application(protocol, tmp_path, monkeypatch):
    """Empty rows under a fitting protocol go on to be scored (and refused there), never silently skipped."""
    plan = _plan(tmp_path)
    plan.spec.protocol = protocol
    monkeypatch.setattr(pipeline, "experiment_id", lambda outcome: "ex-0000000000000000")
    monkeypatch.setattr(pipeline, "score_and_record", lambda *a, **k: (_ for _ in ()).throw(ValueError("no rows")))
    with pytest.raises(pipeline.NotScored):
        pipeline.record(plan, _outcome())
