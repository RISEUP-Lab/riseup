"""The buttons that take the reader to another tab, and the machine line on Models ⑤."""

from __future__ import annotations

import datetime as dt
import sys
import types

import pytest

from riseup.dashboard import jobs
from riseup.dashboard import machine as machine_reader
from riseup.dashboard import navigation
from riseup.dashboard.tabs import models_launch
from riseup.run import _entry
from riseup.viz.views import machine as machine_view
from riseup.viz.views import model as model_view
from tests.dashboard import _journey as j


@pytest.fixture(autouse=True)
def _main_module_restored():
    """``AppTest`` leaves its script as ``__main__``; a process spawned by a later test would run it again."""
    main = sys.modules["__main__"]
    yield
    sys.modules["__main__"] = main


def _on(app, title: str) -> bool:
    return j.ok(app).session_state[navigation.TAB_KEY] == title and app.header[0].value.startswith(title)


def _click(app, title: str, where: str):
    j.release_tab(app)
    j.by_key(app.button, navigation.button_key(title, where)).click().run()
    return app


def _has(app, title: str, where: str) -> bool:
    return j.has_key(app.button, navigation.button_key(title, where))


def _strip_titles(app) -> list[str]:
    return [t.label for t in app.tabs]


@pytest.mark.parametrize("switch", [None, "1"])
def test_the_titles_are_the_strips(monkeypatch, switch):
    """Every tab but Explain, which is drawn, in its place, only where the switch asks for it."""
    if switch is not None:
        monkeypatch.setenv(model_view.EXPLAIN_TAB_VARIABLE, switch)
    assert _strip_titles(j.run(None, "Home")) == list(navigation.shown_titles())
    assert navigation.shown_titles() == tuple(
        title for title in navigation.TAB_TITLES if title != navigation.EXPLAIN or switch == "1")


def test_a_title_that_is_no_tab_is_refused(monkeypatch):
    with pytest.raises(ValueError, match="not one of the tabs"):
        navigation.go_to("Modles", where="here")
    # Explain's too where the strip does not show it: a button to it would quietly open Home.
    with pytest.raises(ValueError, match="'Explain' is not one of the tabs"):
        navigation.go_to(navigation.EXPLAIN, where="here")


@pytest.mark.parametrize("tab", ["Preprocess", "Explore", "Study design", "Models", "Results"])
def test_no_dataset_goes_to_dataset(tab):
    app = j.run(None, tab)
    assert _on(_click(app, "Dataset", "no_dataset"), "Dataset")


@pytest.fixture(scope="module")
def root(tmp_path_factory):
    return j.labelled_root(tmp_path_factory.mktemp("links"))


def test_a_designed_study_goes_to_models_and_the_study_is_still_there(root):
    app = j.design_classification(j.run(root, "Study design"), root)
    assert j.designed_box(j.ok(app)) is not None
    assert _on(_click(app, "Models", "designed"), "Models")
    assert any(s.value == "① Model selection" for s in app.subheader)


def test_models_goes_to_study_design_where_the_study_is_not_finished(root):
    app = j.run(root, "Models")
    assert _on(_click(app, "Study design", "not_designed"), "Study design")


def test_models_with_a_design_offers_no_way_back(root):
    app = j.design_classification(j.run(root, "Study design"), root)
    j.go(app, "Models")
    assert not _has(app, "Study design", "not_designed")


def test_results_with_no_experiment_goes_to_study_design(root):
    app = j.run(root, "Results")
    assert _on(_click(app, "Study design", "no_experiment"), "Study design")


def _finished(monkeypatch, runner_module, outcome):
    record = types.SimpleNamespace(started=dt.datetime.now(dt.UTC), started_utc="2026-11-09T10:00:00",
                                   runner="experiment")
    monkeypatch.setattr(runner_module.jobs, "latest_for", lambda *_a, **_k: record)
    monkeypatch.setattr(runner_module.jobs, "outcome", lambda _r: outcome)
    monkeypatch.setattr(runner_module.jobs, "state", lambda _r: jobs.FINISHED)


@pytest.mark.parametrize("outcome", [{"exit_code": 0, "analysis_id": "ex-1"},
                                     {"exit_code": _entry.EXIT_ALREADY_COMPLETE}])
def test_a_finished_experiment_goes_to_results(root, monkeypatch, outcome):
    _finished(monkeypatch, models_launch, outcome)
    app = j.run(root, "Models")
    assert _on(_click(app, "Results", "last_experiment"), "Results")


def test_a_stopped_experiment_does_not_send_the_reader_to_results(root, monkeypatch):
    _finished(monkeypatch, models_launch, {"exit_code": _entry.EXIT_STOPPED})
    assert not _has(j.run(root, "Models"), "Results", "last_experiment")


def test_the_machine_line_is_beside_the_plan(root, monkeypatch):
    facts = machine_view.Machine(cores=8, memory_bytes=24 * 1024 ** 3, within_limit=False, engine="mps")
    monkeypatch.setattr(machine_reader, "read", lambda: facts)
    models_launch.cache.this_machine.clear()
    finished = types.SimpleNamespace(exit_code=0, errors="", outcome={"plan": {"protocol": "single_split", "n_fits": 1}})
    monkeypatch.setattr(models_launch, "_auto_plan", lambda *_a, **_k: finished)
    monkeypatch.setattr(models_launch.cache, "check_experiment", lambda *_a, **_k: None)

    def draw():
        import streamlit as st

        from riseup.dashboard.tabs import models_launch as launch
        from riseup.dashboard.tabs import study_design

        task = {"task": "trait_supervised", "labelling": "z"}
        design = study_design.Design(analysis="classification", question="prediction", task=task,
                                     target_kind="classes", task_kind="binary", labelled=True, n_classes=2,
                                     protocol="single_split", how_used="hold_out")
        launch.render_step(st.session_state["root"], None, design, {"rungs": {}}, default_name="z", fixed=[],
                           waiting=[])

    from streamlit.testing.v1 import AppTest

    app = AppTest.from_function(draw, default_timeout=60)
    app.session_state["root"] = str(root)
    app.run()
    assert not app.exception
    assert machine_view.machine_line(facts) in [c.value for c in app.caption]
    models_launch.cache.this_machine.clear()


def _drawn_alone(draw, root):
    """``draw`` run on its own, with no strip: what a button's callback left in the strip's key is the test."""
    from streamlit.testing.v1 import AppTest

    app = AppTest.from_function(draw, default_timeout=60)
    app.session_state["root"] = str(root)
    app.run()
    assert not app.exception, app.exception
    return app


def test_tables_built_go_to_explore(root, monkeypatch):
    from riseup.dashboard.tabs import preprocess

    record = types.SimpleNamespace(started_utc="2026-11-09T10:00:00", runner="axivity", root=str(root))
    monkeypatch.setattr(preprocess, "_latest", lambda *_a, **_k: record)
    monkeypatch.setattr(preprocess.jobs, "outcome", lambda _r: {"exit_code": 0})

    def draw():
        import streamlit as st

        from riseup.dashboard.tabs import preprocess as tab

        tab._render_last_run(st.session_state["root"], only=tab.pp.TABLES_RUNNERS)

    app = _drawn_alone(draw, root)
    j.by_key(app.button, navigation.button_key("Explore", "tables_built")).click().run()
    assert app.session_state[navigation.TAB_KEY] == "Explore"


def test_tables_checked_go_to_explore_though_the_button_is_drawn_under_another(root, monkeypatch):
    """The button appears only on the run the **Check** button was pressed in, and its callback must still fire."""
    from riseup.dashboard.tabs import preprocess
    from riseup.run import check_tables

    monkeypatch.setattr(check_tables, "check_store", lambda *_a, **_k: (types.SimpleNamespace(ok=True), None))
    monkeypatch.setattr(preprocess, "_render_report", lambda _report: None)

    def draw():
        import streamlit as st

        from riseup.dashboard.tabs import preprocess as tab

        tab._render_own_tables(st.session_state["root"], None)

    app = _drawn_alone(draw, root)
    j.by_key(app.button, f"{preprocess._KEY}.check_tables").click().run()
    assert not app.exception, app.exception
    j.by_key(app.button, navigation.button_key("Explore", "tables_checked")).click().run()
    assert app.session_state[navigation.TAB_KEY] == "Explore"
