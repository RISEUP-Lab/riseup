"""How a run that ended for want of memory is said: on Preprocess, on Models, for the label and split steps
(``pane.last_outcome``) and for explanations (``tabs/results_explain._render_last``).

- **A run that left no outcome** names memory as the likeliest cause on a laptop, beside the other two, with what to
  do next (``viz.views.machine.NO_OUTCOME_CAUSES``).
- **An outcome recording** ``out_of_memory`` (a runner that caught ``MemoryError``) is said in a plain sentence
  (``viz.views.machine.OUT_OF_MEMORY``) with the same next steps, not as an error to read in the log.
- **An outcome written before that field existed** reads as it always did.
"""

from __future__ import annotations

import pathlib
import types

import pytest
from streamlit.testing.v1 import AppTest

from riseup.dashboard import jobs
from riseup.dashboard import pane
from riseup.dashboard.tabs import models_launch
from riseup.dashboard.tabs import preprocess
from riseup.dashboard.tabs import results_explain
from riseup.run import _entry
from riseup.viz.views import machine as machine_view


def _record(root: pathlib.Path, runner: str) -> types.SimpleNamespace:
    return types.SimpleNamespace(started_utc="2026-11-18T10:00:00", runner=runner, root=str(root),
                                 argv=("--kept", "an-analysis/a-rung"), command=f"python -m riseup.run.{runner}")


def _drawn(draw, root: pathlib.Path) -> AppTest:
    app = AppTest.from_function(draw, default_timeout=60)
    app.session_state["root"] = str(root)
    app.run()
    assert not app.exception, app.exception
    return app


def _said(app: AppTest) -> list[str]:
    return [w.value for w in app.warning] + [e.value for e in app.error] + [i.value for i in app.info]


def _ended(monkeypatch, record, outcome: dict | None) -> None:
    monkeypatch.setattr(jobs, "outcome", lambda _r: outcome)
    monkeypatch.setattr(jobs, "state", lambda _r: jobs.VANISHED if outcome is None else jobs.FINISHED)
    monkeypatch.setattr(jobs, "tail", lambda _r, n=30: ["MemoryError"])
    monkeypatch.setattr(jobs, "latest_for", lambda _root, runner=None: record if runner == record.runner else None)
    monkeypatch.setattr(preprocess, "_latest", lambda *_a, **_k: record)


def _preprocess(root):
    def draw():
        import streamlit as st

        from riseup.dashboard.tabs import preprocess as tab

        tab._render_last_run(st.session_state["root"], only=tab.pp.TABLES_RUNNERS)

    return _drawn(draw, root)


def _models(root):
    def draw():
        import streamlit as st

        from riseup.dashboard.tabs import models_launch as tab

        tab.render_last(st.session_state["root"])

    return _drawn(draw, root)


def _labels(root):
    def draw():
        import streamlit as st

        from riseup.dashboard import pane as tab

        tab.last_outcome(st.session_state["root"], "labels", "the label file is written.")

    return _drawn(draw, root)


def _explain(root):
    def draw():
        import streamlit as st

        from riseup.dashboard import jobs as jobs_module
        from riseup.dashboard.tabs import results_explain as tab

        root = st.session_state["root"]
        tab._render_last(root, jobs_module.latest_for(root, "explain"), "an-analysis/a-rung")

    return _drawn(draw, root)


ENDINGS = [
    (_preprocess, "axivity", preprocess.MEMORY_NEXT_STEP),
    (_models, models_launch.RUNNER, models_launch.MEMORY_NEXT_STEP),
    (_labels, "labels", pane.MEMORY_NEXT_STEP),
    (_explain, "explain", results_explain.MEMORY_NEXT_STEP),
]


@pytest.mark.parametrize("tab, runner, next_step", ENDINGS)
def test_a_run_that_left_no_outcome_names_memory_first_and_what_to_do(tmp_path, monkeypatch, tab, runner, next_step):
    _ended(monkeypatch, _record(tmp_path, runner), None)
    [said] = _said(tab(tmp_path))
    assert "ended without reporting how" in said
    assert machine_view.NO_OUTCOME_CAUSES in said and next_step in said
    assert "ran out of memory" in machine_view.NO_OUTCOME_CAUSES
    assert "close other programs" in next_step.lower()


@pytest.mark.parametrize("tab, runner, next_step", ENDINGS)
def test_an_outcome_that_ran_out_of_memory_says_so_plainly(tmp_path, monkeypatch, tab, runner, next_step):
    _ended(monkeypatch, _record(tmp_path, runner),
           {"exit_code": _entry.EXIT_OUT_OF_MEMORY, _entry.OUT_OF_MEMORY_KEY: True})
    app = tab(tmp_path)
    [said] = [e.value for e in app.error]
    assert machine_view.OUT_OF_MEMORY in said and next_step in said
    assert "with an error" not in said


def test_preprocess_names_fewer_participants_at_a_time():
    assert "fewer participants at a time" in preprocess.MEMORY_NEXT_STEP


@pytest.mark.parametrize("tab, runner, words", [
    (_preprocess, "axivity", "stopped with an error"),
    (_models, models_launch.RUNNER, "stopped with an error"),
    (_labels, "labels", "stopped without writing, and said why"),
    (_explain, "explain", "stopped without finishing, and said why"),
])
def test_an_outcome_from_before_the_field_reads_as_it_did(tmp_path, monkeypatch, tab, runner, words):
    _ended(monkeypatch, _record(tmp_path, runner), {"exit_code": 1})
    [said] = [e.value for e in tab(tmp_path).error]
    assert words in said and machine_view.OUT_OF_MEMORY not in said


def test_an_experiment_that_stopped_for_a_reason_the_page_knows_says_it_in_plain_words(tmp_path, monkeypatch):
    """A round in which no model could be scored stops the experiment (``pipeline.NothingChosen``, printed after
    ``FAILED:``). Models says where, what happened and what to try, with what the experiment printed under it."""
    from riseup.experiments import pipeline
    from riseup.viz.views import refusals

    choice = {"among": ["kmeans"], "selection_data": pipeline.SELECTION_DATA[("nested_cv", "holdout")],
              "per_round": [{"outer_round": 1, "chosen": None}],
              "rungs": {"kmeans": {"rounds": [{"status": "failed", "reason": "its clusters could not be scored"}]}}}
    printed = ["fit runs         : 6", "", "FAILED: " + pipeline.nothing_chosen(choice, protocol="nested_cv")]
    _ended(monkeypatch, _record(tmp_path, models_launch.RUNNER), {"exit_code": 1})
    monkeypatch.setattr(jobs, "tail", lambda _r, n=30: printed)
    app = _models(tmp_path)
    [said] = [e.value for e in app.error]
    assert said == refusals.message(refusals.plain("\n".join(printed)))
    assert "In round 1, no model could be scored" in said and "Models ③" in said
    assert [c.value for c in app.code] == ["\n".join(printed)]  # verbatim, under the details
    assert any("stopped" in m.value for m in app.markdown)
