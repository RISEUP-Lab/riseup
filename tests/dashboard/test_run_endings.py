"""How a run that ended for want of memory is said: on Preprocess, on Models, for the label and split steps
(``pane.last_outcome``) and for explanations (``tabs/explain._render_last``).

- **A run that left no outcome** names memory as the likeliest cause on a laptop, beside the other two, with what to
  do next (``viz.views.machine.NO_OUTCOME_CAUSES``).
- **An outcome recording** ``out_of_memory`` (a runner that caught ``MemoryError``) is said in a plain sentence
  (``viz.views.machine.OUT_OF_MEMORY``) with the same next steps, not as an error to read in the log.
- **An outcome written before that field existed** reads as it always did.
"""

from __future__ import annotations

import json
import pathlib
import types

import pytest
from streamlit.testing.v1 import AppTest

from riseup.dashboard import jobs
from riseup.dashboard import pane
from riseup.dashboard.tabs import models_launch
from riseup.dashboard.tabs import preprocess
from riseup.dashboard.tabs import explain as explain_tab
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
        from riseup.dashboard.tabs import explain as tab

        root = st.session_state["root"]
        tab._render_last(root, jobs_module.latest_for(root, "explain"), "an-analysis/a-rung")

    return _drawn(draw, root)


ENDINGS = [
    (_preprocess, "axivity", preprocess.MEMORY_NEXT_STEP),
    (_models, models_launch.RUNNER, models_launch.MEMORY_NEXT_STEP),
    (_labels, "labels", pane.MEMORY_NEXT_STEP),
    (_explain, "explain", explain_tab.MEMORY_NEXT_STEP),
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


def test_a_stopped_explanation_says_what_it_keeps_over_several_rounds_and_of_a_single_model(tmp_path, monkeypatch):
    """An explanation over several rounds keeps each round as it finishes it, so a stop, or running out of memory,
    keeps those rounds, and starting it again with the same choices continues it; one of a single model has no
    finished round to keep, and starts again. Both said, wherever a stop is spoken of."""
    _ended(monkeypatch, _record(tmp_path, "explain"), {"exit_code": _entry.EXIT_STOPPED})
    [said] = _said(_explain(tmp_path))
    assert explain_tab.STOP_KEEPS in said and explain_tab.STOP_KEEPS in explain_tab.MEMORY_NEXT_STEP
    assert "keeps each round it finished" in explain_tab.STOP_KEEPS and "continues it" in explain_tab.STOP_KEEPS
    assert "one of a single model keeps nothing until it finishes, and starts again" in explain_tab.STOP_KEEPS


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


@pytest.mark.parametrize("runner, words", [
    ("axivity", "nothing to do: the tables were already complete."),
    (preprocess.pp.FEATURES_RUNNER, "nothing to do: every feature set it was asked for was already complete."),
    ("eplus_materialize", "nothing to do: the recordings were already indexed, and the index is up to date."),
])
def test_a_run_with_nothing_to_do_names_what_was_already_complete(tmp_path, monkeypatch, runner, words):
    """The windowing runner exits ``EXIT_ALREADY_COMPLETE`` when every feature set it names is complete, so the
    Features pane says feature sets where the Tables pane says tables."""
    _ended(monkeypatch, _record(tmp_path, runner), {"exit_code": _entry.EXIT_ALREADY_COMPLETE})
    [said] = [i.value for i in _preprocess(tmp_path).info]
    assert said.endswith(words), said


# --- how a table build ended: everyone left out, a stop, a refused command -------------------------------------------


def _ended_with(monkeypatch, record, outcome: dict, printed: list[str]) -> None:
    _ended(monkeypatch, record, outcome)
    monkeypatch.setattr(jobs, "tail", lambda _r, n=30: printed)


def test_a_build_that_left_everyone_out_says_so_with_the_reasons_and_the_next_step(tmp_path, monkeypatch):
    from riseup.viz.views import preprocess as pp

    outcome = {"exit_code": 1, "n_written": 0, "complete": False, "failed": [], "n_batches": 1,
               "n_batches_pending": 0, "refused": [{"participant_id": "sub-001", "reason": "no accelerometer"}]}
    _ended_with(monkeypatch, _record(tmp_path, "e4"), outcome, ["No participant produced a canonical table."])
    app = _preprocess(tmp_path)
    [said] = _said(app)
    assert pp.NOBODY_WRITTEN_WORDS in said and pp.BUILD_AGAIN_STEP in said and "--overwrite" in said
    assert "stopped with an error" not in said and not app.code  # not an error to read in the log
    [left_out] = app.expander
    assert "left out on purpose" in left_out.label
    captions = [c.value for c in app.caption]
    assert not any("complete without them" in c for c in captions)  # nothing was made to be complete


def test_the_refused_of_a_finished_build_are_said_beside_complete_tables(tmp_path, monkeypatch):
    outcome = {"exit_code": 0, "n_written": 3, "complete": True, "failed": [],
               "refused": [{"participant_id": "sub-001", "reason": "no accelerometer"}]}
    _ended_with(monkeypatch, _record(tmp_path, "e4"), outcome, [])
    app = _preprocess(tmp_path)
    assert any("complete without them" in c.value for c in app.caption)


def _without_sensors(root: pathlib.Path, recorded: dict) -> None:
    """A build record at ``root`` keeping ``recorded`` as the participants made without a sensor."""
    from riseup.preprocessing.io import canonical

    path = pathlib.Path(canonical.build_record_path(root))
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"build_id": "b", "complete": True, canonical.PARTICIPANTS_WITHOUT_SENSORS: recorded}),
                    encoding="utf-8", newline="\n")


def test_a_finished_build_lists_the_participants_it_made_without_a_sensor(tmp_path, monkeypatch):
    _without_sensors(tmp_path, {"bvp": {"every_session": ["sub-002"], "some_sessions": []},
                                "eda": {"every_session": [], "some_sessions": ["sub-001"]}})
    outcome = {"exit_code": 0, "n_written": 3, "complete": True, "failed": [],
               "refused": [{"participant_id": "sub-003", "reason": "no accelerometer"}]}
    _ended_with(monkeypatch, _record(tmp_path, "e4"), outcome, [])
    app = _preprocess(tmp_path)
    labels = [e.label for e in app.expander]
    assert labels == ["1 participant was left out on purpose",
                      "2 participants were built without a sensor in some or all of their sessions"]
    assert any("quality record" in c.value for c in app.caption)
    refused, table = app.dataframe  # the refused participants first, as the end-of-build summary lists them
    assert refused.value.to_dict("records") == outcome["refused"]
    assert table.value.to_dict("records") == [
        {"Participant": "sub-002", "Sensor": preprocess.pp.SECTION_PULSE, "Missing in": "every session"},
        {"Participant": "sub-001", "Sensor": preprocess.pp.SECTION_EDA, "Missing in": "some sessions"},
    ]


@pytest.mark.parametrize("recorded, code", [({}, 0), ({"eda": {"every_session": ["sub-001"], "some_sessions": []}},
                                                       _entry.EXIT_STOPPED)])
def test_nothing_is_listed_when_nobody_lacked_a_sensor_or_the_build_did_not_finish(tmp_path, monkeypatch, recorded,
                                                                                    code):
    _without_sensors(tmp_path, recorded)
    _ended_with(monkeypatch, _record(tmp_path, "e4"), {"exit_code": code, "complete": code == 0, "failed": []}, [])
    assert not [e for e in _preprocess(tmp_path).expander if "without a sensor" in e.label]


@pytest.mark.parametrize("code", [_entry.EXIT_INTERRUPTED, _entry.EXIT_STOPPED])
def test_a_build_stopped_with_ctrl_c_or_the_stop_button_reads_as_a_stop(tmp_path, monkeypatch, code):
    _ended_with(monkeypatch, _record(tmp_path, "e4"), {"exit_code": code}, ["KeyboardInterrupt"])
    app = _preprocess(tmp_path)
    [said] = _said(app)
    assert "stopped. Everything written so far is kept" in said
    assert not app.error and not app.code


USAGE = ["usage: e4.py [-h] --data-root DATA_ROOT", "              [--eda-max-slew X]",
         "e4.py: error: --eda-max-slew: max_slew_us_per_s must be positive, got 0.0"]


@pytest.mark.parametrize("tab, runner", [(_preprocess, "e4"), (_labels, "labels")])
def test_a_refused_command_is_said_in_its_error_line_alone(tmp_path, monkeypatch, tab, runner):
    _ended_with(monkeypatch, _record(tmp_path, runner), {"exit_code": 2}, USAGE)
    app = tab(tmp_path)
    [said] = _said(app)
    assert said.endswith("RISE UP refused the command: --eda-max-slew: max_slew_us_per_s must be positive, got 0.0")
    assert "usage:" not in said and not app.code
