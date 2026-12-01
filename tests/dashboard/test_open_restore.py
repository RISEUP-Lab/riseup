"""An opened experiment survives in the browser: every value it put in either tab, whichever tab came first.

Opening is a button's callback on Study design (``study_design.open_saved``), which puts the experiment's values
into both tabs' forms (``pane.put``). Streamlit tells the browser a widget's value only when that value was set
during the run that draws it, and a widget drawn without that flag shows its default there and sends it back at the
next rerun. So before the fix a Models widget (①, the score, the cut-off, the name) came up empty in the browser,
and the next click lost the opened value, whichever tab was visited first. AppTest keeps the server's value, so
every run here is made as a browser makes it (``_journey.run_as_the_browser``), and the flag is checked directly.

On the stranger root (``_journey.labelled_root``), three experiments saved through the page: nested
cross-validation choosing by cross-validation over the remaining folds with a cut-off chosen on the model-selection
set (as a demo study might), Hold-out with a cut-off given as a number (no ①), and a clustering under Describe. Beyond
the opened values: what the reader changes afterwards stays changed (Streamlit holds a value put before its
widget was first drawn under the bare key, which ``pane.keep`` now deletes); a second experiment opened replaces
the first whole; the tick replacing a saved file is given afresh per name and per opening; an objective the
study no longer allows does not come back; and a recorded experiment started again from Models behaves the same.
"""

from __future__ import annotations

import pytest
import streamlit as st

from riseup.dashboard import jobs
from riseup.experiments import specs
from riseup.viz.views import models_view
from tests.dashboard import _journey as j

pytest.importorskip("sklearn")


@pytest.fixture(autouse=True)
def _home(tmp_path, monkeypatch):
    monkeypatch.setenv(jobs.HOME_ENV, str(tmp_path / "home"))
    st.cache_data.clear()


def _save(app, root, name: str, description: str) -> None:
    j.models_step(app, root, 5)
    j.by_key(app.text_input, j.models_key("name", root)).input(name).run()
    j.by_key(j.ok(app).text_input, j.models_key("description", root)).input(description).run()
    j.save(app, root)
    assert name in specs.list_specs(root, specs.EXPERIMENTS), j.texts(app)


def _saved_root(tmp_path):
    """The stranger root with three experiments saved through the page (the module docstring)."""
    root = j.labelled_root(tmp_path)
    k = lambda name: j.models_key(name, root)  # noqa: E731
    d = lambda name: j.design_key(name, root)  # noqa: E731
    # Nested cross-validation, cross-validation over the remaining folds, a cut-off chosen on the selection set.
    app = j.design_classification(j.run(root, "Study design"), root, design="nested_cross_validation")
    j.go(app, "Models")
    j.by_key(app.radio, k("classification.inner")).set_value("cv").run()
    j.by_key(j.models_step(app, root, 3).selectbox, k("classification.metric")).select("auroc").run()
    j.choose_cutoff(app, root, "tuned", objective="youden")
    _save(app, root, "nested", "every round chooses by cross-validation")
    # Hold-out: no ①; a cut-off given as a number.
    app = j.design_classification(j.run(root, "Study design"), root)
    j.go(app, "Models")
    j.by_key(j.models_step(app, root, 3).selectbox, k("classification.metric")).select("auroc").run()
    j.choose_cutoff(app, root, "fixed", value=0.4)
    _save(app, root, "held", "a hold-out with its own cut-off")
    # A clustering of everyone, described.
    app = j.run(root, "Study design")
    j.by_key(app.radio, d("analysis.unlabelled")).set_value("clustering").run()
    j.by_key(j.design_step(j.ok(app), root, 2).radio, d("cl.who")).set_value("everyone").run()
    j.by_key(j.ok(app).multiselect, d("cl.groupings")).select("z").run()
    j.set_windows_by_hand(app, root)
    j.by_key(j.design_step(app, root, 4).radio, d("level")).set_value("session").run()
    j.use_dataset(app, root, "describe")
    j.go(app, "Models")
    j.by_key(app.number_input, k("cl.floor_k")).set_value(3).run()
    j.by_key(j.ok(app).selectbox, f"riseup.models.add.cl.model.{root}").select("kmeans").run()
    j.by_key(j.ok(app).selectbox, f"riseup.models.add.sex.kmeans.{root}").select("zustand").run()
    j.by_key(j.ok(app).number_input, f"riseup.models.set.kmeans.value.n_clusters.{root}").set_value(3).run()
    j.by_key(j.ok(app).button, f"riseup.models.add.do.cl.go.{root}").click().run()
    _save(j.ok(app), root, "everyone", "everyone put in clusters")
    return root


#: What each saved experiment puts in the Models tab's form, by the key's name (``_journey.models_key``).
MODELS_VALUES = {
    "nested": {"classification.inner": "cv", "classification.metric": "auroc", "classification.cutoff": "tuned",
               "classification.cutoff_objective": "youden", "name": "nested",
               "description": "every round chooses by cross-validation"},
    "held": {"classification.metric": "auroc", "classification.cutoff": "fixed", "classification.cutoff_value": 0.4,
             "name": "held", "description": "a hold-out with its own cut-off"},
    "everyone": {"cl.floor": True, "cl.floor_k": 3, "name": "everyone", "description": "everyone put in clusters"},
}

#: What each puts in Study design's form.
DESIGN_VALUES = {
    "nested": {"analysis": "classification", "labelling": "z", "groups.picked.z": ["a", "b"], "positive": "b",
               "used": "nested_cross_validation", "split": "mine_v1", "unit.length": 1, "level": "session"},
    "held": {"analysis": "classification", "labelling": "z", "groups.picked.z": ["a", "b"], "positive": "b",
             "used": "hold_out", "split": "mine_v1", "unit.length": 1, "level": "session"},
    "everyone": {"analysis.unlabelled": "clustering", "cl.who": "everyone", "cl.groupings": ["z"], "used": "describe",
                 "unit.length": 1, "level": "session"},
}


def _design_values(app, root, expected, *, flagged: bool = False) -> dict:
    """Study design's values, read step by step (``_journey.design_values_as_the_browser``): the tab draws one step
    at a time, and is left on the last step it could open."""
    return j.design_values_as_the_browser(app, root, expected, flagged=flagged)


def _models_values(app, root, expected, *, flagged: bool = False) -> dict:
    """The Models tab's values, read step by step (``_journey.models_values_as_the_browser``): the tab draws one
    step at a time, and is left on its last step, ⑤."""
    return j.models_values_as_the_browser(app, root, expected, flagged=flagged)


def _open(root, name: str, first: str):
    """A new session: ``first`` visited, then Study design, the experiment opened, every run as a browser makes it."""
    app = j.run(root, first)
    j.as_the_browser_shows(app, set())
    if first != "Study design":
        j.run_as_the_browser(app, "Study design")
    j.by_key(app.selectbox, j.design_key("open_name", root)).select(name)
    j.run_as_the_browser(app)
    j.by_key(app.button, f"riseup.design.do.open.{root}").click()
    j.run_as_the_browser(app)
    assert any(f"`{name}` is open here and on the **Models** tab" in s.value for s in app.success), j.texts(app)
    return app


@pytest.fixture(scope="module")
def saved(tmp_path_factory):
    with pytest.MonkeyPatch.context() as patch:
        patch.setenv(jobs.HOME_ENV, str(tmp_path_factory.mktemp("home")))
        st.cache_data.clear()
        return _saved_root(tmp_path_factory.mktemp("saved"))


@pytest.mark.parametrize("first", ["Models", "Study design", "Home"])
@pytest.mark.parametrize("name", ["nested", "held", "everyone"])
def test_every_opened_value_survives_in_the_browser_whichever_tab_came_first(saved, name, first):
    root = saved
    app = _open(root, name, first)
    design = DESIGN_VALUES[name]
    # Every step is answered by what was opened, so Study design lands on its end view, Your study.
    assert j.design_step_open(app, root) == j.DESIGN_END and j.designed_box(app) is not None
    assert _design_values(app, root, design, flagged=True) == design  # each step opened in turn, drawn flagged
    # Models, for the first time: each opened widget is drawn with its value flagged for the browser.
    j.run_as_the_browser(app, "Models")
    expected = MODELS_VALUES[name]
    assert _models_values(app, root, expected, flagged=True) == expected  # each step opened in turn
    # A click elsewhere on the page, twice: nothing is lost.
    for _ in range(2):
        j.run_as_the_browser(app)
        assert _models_values(app, root, expected) == expected
    assert not [c.value for c in app.caption if c.value.startswith("Still to choose")], j.texts(app)
    # To Study design and back, as a reader goes: both tabs' values where they were.
    j.run_as_the_browser(app, "Study design")
    assert _design_values(app, root, design) == design
    j.run_as_the_browser(app, "Models")
    j.run_as_the_browser(app)
    assert _models_values(app, root, expected) == expected
    # What is composed from them is what was saved: the loaders accept the same two specs.
    j.step_as_the_browser(app, "riseup.models", root, 5)
    assert models_view.SETTINGS_PASSED in j.checklist(app, models_view.CHECK_PASSED), j.texts(app)


def test_an_experiment_with_named_groups_opens_under_its_own_name(saved):
    """Groups named apart from the categories they hold (*patients* and *controls*, say) open as named
    groups on Study design, and the experiment keeps its own name on Models: ``study_design.load`` once named it after
    the last group (its loop rebound ``name``)."""
    root = saved
    experiment, task = specs.read_experiment(root, "nested")
    task = {**task, "classes": {"first": ["a"], "second": ["b"]}, "positive_class": "second"}
    specs.write_specs(root, "renamed", task, {k: v for k, v in experiment.items() if k != "task"}, overwrite=True)
    app = _open(root, "renamed", "Models")
    d = lambda name: j.design_key(name, root)  # noqa: E731
    shown = j.keyed_widgets(j.step_as_the_browser(app, "riseup.design", root, 2))  # the groups are ②'s
    assert [shown[d(f"groups.merge_name.z.{i}")].value for i in range(2)] == ["first", "second"]
    j.run_as_the_browser(app, "Models")
    j.run_as_the_browser(app)
    assert _models_values(app, root, {"name": 0, "classification.inner": 0}) == {
        "name": "renamed", "classification.inner": "cv"}


def _round_trip(app):
    """Study design and back to Models, then a click elsewhere, each run as a browser makes it."""
    j.run_as_the_browser(app, "Study design")
    j.run_as_the_browser(app, "Models")
    j.run_as_the_browser(app)
    return app


def test_what_the_reader_changes_after_opening_survives_every_return(saved):
    """Opened, then on Models a new description and a cut-off of 0.6 instead of 0.4; to Study design and back,
    twice: the reader's values, never the opened ones. A description cleared stays cleared. Streamlit holds a value
    put before its widget was first drawn under the bare key, and ``pane.keep`` read it back over the reader's."""
    root = saved
    k = lambda name: j.models_key(name, root)  # noqa: E731
    app = _open(root, "held", "Models")
    j.run_as_the_browser(app, "Models")
    j.by_key(app.text_input, k("description")).input("changed by the reader")
    j.run_as_the_browser(app)
    j.by_key(j.step_as_the_browser(app, "riseup.models", root, 3).number_input,
             k("classification.cutoff_value")).set_value(0.6)
    j.run_as_the_browser(app)
    changed = {"description": "changed by the reader", "classification.cutoff_value": 0.6, "name": "held"}
    for _ in range(2):
        assert _models_values(_round_trip(app), root, changed) == changed
    j.by_key(app.text_input, k("description")).input("")
    j.run_as_the_browser(app)
    for _ in range(2):
        assert _models_values(_round_trip(app), root, {"description": ""}) == {"description": ""}


@pytest.mark.parametrize("click_first", [True, False], ids=["a-click-on-study-design", "straight-to-models"])
def test_a_second_experiment_opened_replaces_the_first_whole(saved, click_first):
    """``nested`` opened and shown on Models, then ``held`` opened on Study design (one more click there,
    or none) and Models shown: held's name, description and cut-off with held's models, nothing of nested's, and
    Check passes on held's two specs. Before, nested's name, description and cut-off came back beside held's
    models, so a Save would have written a mixed experiment under the wrong name."""
    root = saved
    app = _open(root, "nested", "Models")
    j.run_as_the_browser(app, "Models")
    assert _models_values(app, root, MODELS_VALUES["nested"]) == MODELS_VALUES["nested"]
    j.run_as_the_browser(app, "Study design")
    j.by_key(app.selectbox, j.design_key("open_name", root)).select("held")
    j.run_as_the_browser(app)
    j.by_key(app.button, f"riseup.design.do.open.{root}").click()
    j.run_as_the_browser(app)
    if click_first:
        j.run_as_the_browser(app)
    assert _design_values(app, root, DESIGN_VALUES["held"]) == DESIGN_VALUES["held"]
    j.run_as_the_browser(app, "Models")
    j.run_as_the_browser(app)
    assert _models_values(app, root, MODELS_VALUES["held"]) == MODELS_VALUES["held"]
    assert _models_values(app, root, {"classification.inner": None}) == {"classification.inner": "<not drawn>"}
    saved_held, _ = specs.read_experiment(root, "held")
    listed = [m.value for m in j.step_as_the_browser(app, "riseup.models", root, 2).markdown]  # the models are ②'s
    assert all(any(f"(`{rung}`)" in line for line in listed) for rung in saved_held["rungs"]), listed
    j.step_as_the_browser(app, "riseup.models", root, 5)
    assert models_view.SETTINGS_PASSED in j.checklist(app, models_view.CHECK_PASSED), j.texts(app)


#: The tick that lets Save or Launch replace a saved experiment of the name given, drawn where the saved file is
#: not already what the page holds (``models_launch.render_step``).
REPLACE_LABEL = "Replace the saved experiment of this name"


def _replace_box(app):
    (box,) = [c for c in app.checkbox if c.label == REPLACE_LABEL]
    return box


def test_the_tick_replacing_a_saved_file_is_given_afresh_for_each_name_and_each_opening(saved):
    """Replacing a saved experiment is ticked for one name: changing the name to another saved one shows the box
    unticked; opening an experiment again shows it unticked (``models_launch.replace_key``, forgotten by
    ``models.load``). Before, one tick per dataset carried to every name and opening, so a Save overwrote a file
    with no fresh tick. The box is drawn only where the saved file is not what the page holds: an experiment opened
    and left as it is asks no tick."""
    root = saved
    k = lambda name: j.models_key(name, root)  # noqa: E731

    def change(app):  # the page no longer holds the saved file
        j.by_key(app.text_input, k("description")).input("asked another way")
        j.run_as_the_browser(app)

    app = _open(root, "held", "Models")
    j.run_as_the_browser(app, "Models")
    j.step_as_the_browser(app, "riseup.models", root, 5)
    assert not [c for c in app.checkbox if c.label == REPLACE_LABEL]  # as saved: nothing to replace
    assert models_view.saved_words("held") in [s.value for s in app.success]
    change(app)
    _replace_box(app).check()
    j.run_as_the_browser(app)
    assert _replace_box(app).value is True
    j.by_key(app.text_input, k("name")).input("nested")
    j.run_as_the_browser(app)
    assert _replace_box(app).value is False
    _replace_box(app).check()
    j.run_as_the_browser(app)
    # Opened again: unticked, for its own name and for every other ticked before.
    j.run_as_the_browser(app, "Study design")
    j.by_key(app.selectbox, j.design_key("open_name", root)).select("held")
    j.run_as_the_browser(app)
    j.by_key(app.button, f"riseup.design.do.open.{root}").click()
    j.run_as_the_browser(app)
    j.run_as_the_browser(app, "Models")
    j.step_as_the_browser(app, "riseup.models", root, 5)
    change(app)
    assert _replace_box(app).value is False
    j.by_key(app.text_input, k("name")).input("nested")
    j.run_as_the_browser(app)
    assert _replace_box(app).value is False


def test_an_objective_the_study_no_longer_allows_is_forgotten_not_brought_back(saved):
    """A cut-off chosen to make F1 largest needs people recruited as they come (Study design ⑥): told they were
    not, the study no longer allows F1 and Models asks again; told again they were, F1 is not put back
    (``pane.forget``): before, only the session's copy was dropped and ``pane.keep`` restored it."""
    root = saved
    k = lambda name: j.models_key(name, root)  # noqa: E731
    d = lambda name: j.design_key(name, root)  # noqa: E731
    app = _open(root, "held", "Models")
    j.step_as_the_browser(app, "riseup.design", root, 6)  # opened: on the end view; the recruitment is ⑥'s
    j.by_key(app.radio, d("representative")).set_value("all")
    j.run_as_the_browser(app)
    j.run_as_the_browser(app, "Models")
    j.by_key(j.step_as_the_browser(app, "riseup.models", root, 3).radio, k("classification.cutoff")).set_value("tuned")
    j.run_as_the_browser(app)
    j.by_key(app.selectbox, k("classification.cutoff_objective")).select("f1")
    j.run_as_the_browser(app)
    assert j.by_key(app.selectbox, k("classification.cutoff_objective")).value == "f1"
    # Each visit to Models is one run, with no click there before the study changes back (a click would make the
    # empty answer the one kept, hiding the fault).
    for recruited in ("none", "all"):
        j.run_as_the_browser(app, "Study design")
        j.by_key(app.radio, d("representative")).set_value(recruited)
        j.run_as_the_browser(app)
        j.run_as_the_browser(app, "Models")
        assert j.by_key(app.selectbox, k("classification.cutoff_objective")).value is None, recruited


def test_an_experiment_whose_windows_are_a_feature_sets_opens_with_that_feature_set(tmp_path):
    """An experiment designed on a feature set's windows (③ *Use a feature set's windows*), saved, then opened
    again, never comes back as *Set the windows yourself*, nor does the study's summary lose *(feature set ...)*,
    the windows being the same. A task keeps its windows, not the set ③ named, so the set is found again from
    them (``study_design_view.opened_feature_set``): ③ and the summary come back as they were saved."""
    from riseup.run import labels as labels_runner
    from riseup.viz.views import model as model_view
    from tests.models import _kept_root as kr

    root = j.e4_shaped_root(tmp_path)
    assert labels_runner.main(model_view.labels_argv(root, labelling="bands", column="punkte", mode="session",
                                                     bands="lo=:15,hi=15:")) == 0
    d = lambda name: j.design_key(name, root)  # noqa: E731
    app = j.design_up_to(j.run(root, "Study design"), root, 3, labelling="bands", categories=("hi", "lo"),
                         positive="hi")
    j.use_feature_set(app, root, kr.STORE)
    j.by_key(j.design_step(app, root, 4).radio, d("level")).set_value("session").run()
    j.use_dataset(app, root, "hold_out", split=kr.SPLIT, recruitment="none")
    designed = j.summary_lines(j.ok(app))
    assert any(line.endswith(f"(feature set `{kr.STORE}`)") for line in designed), designed
    j.go(app, "Models")
    j.by_key(j.models_step(app, root, 3).selectbox, j.models_key("classification.metric", root)).select("auroc").run()
    j.choose_cutoff(app, root, "none")
    _save(app, root, "on_a_set", "windows from a feature set")

    app = _open(root, "on_a_set", "Study design")
    assert j.summary_lines(app) == designed
    shown = j.keyed_widgets(j.step_as_the_browser(app, "riseup.design", root, 3))
    assert shown[d("unit_source")].value == "feature_set" and shown[d("unit_set")].value == kr.STORE
    assert not j.has_key(app.number_input, d("unit.length"))  # not set by hand


@pytest.fixture(scope="module")
def recorded(tmp_path_factory):
    from tests.experiments import _analyse_roots as ar

    return ar.clustering_root(tmp_path_factory.mktemp("recorded"))


def test_a_recorded_experiment_started_again_from_models_survives_in_the_browser(recorded):
    """The runs list's **Start a new experiment from this one** (``models_runs._reuse`` -> ``open_recorded``) puts
    from the Models tab: Study design holds the question as it ran and Models the experiment, flagged for the
    browser, through clicks and a round trip."""
    from tests.models import _kept_root as kr

    root = recorded.root
    app = j.run(root, "Models")
    j.as_the_browser_shows(app, set())
    j.by_key(app.selectbox, f"riseup.models.runs.record.{root}").select(recorded.descriptive)
    j.run_as_the_browser(app)
    j.by_key(app.button, f"riseup.models.runs.do.reuse.{root}").click()
    j.run_as_the_browser(app)
    assert any("is open, as it ran, on the **Study design** and **Models** tabs" in s.value for s in app.success)
    design = {"analysis.unlabelled": "clustering", "cl.who": "states", "labelling": kr.LABELLING,
              "cl.groupings": ["sex"], "used": "describe"}
    models = {"cl.floor": True, "cl.floor_k": 2, "name": f"from_{recorded.descriptive}"}
    j.run_as_the_browser(app, "Study design")
    assert _design_values(app, root, design) == design
    j.run_as_the_browser(app, "Models")
    assert _models_values(app, root, models, flagged=True) == models
    for _ in range(2):
        j.run_as_the_browser(app)
        assert _models_values(app, root, models) == models
    assert _models_values(_round_trip(app), root, models) == models
    j.run_as_the_browser(app, "Study design")
    assert _design_values(app, root, design) == design


def test_before_the_fix_the_browser_would_have_lost_them(saved, monkeypatch):
    """The cause, held, so the browser's runs above are known to catch it: with ``pane.keep`` as it was (a put value
    not set again in the run that first draws its widget), the browser is not told ①, and the next click loses it,
    as seen in the app."""
    from riseup.dashboard import pane

    def keep_as_it_was(prefix: str) -> None:
        ss = st.session_state
        kept = ss.setdefault(pane._store(prefix), {})
        for key in ss.setdefault(pane._registry(prefix), set()):
            if key in ss:
                kept[key] = ss[key]
            elif key in kept:
                ss[key] = kept[key]

    monkeypatch.setattr(pane, "keep", keep_as_it_was)
    root = saved
    app = _open(root, "nested", "Models")
    j.run_as_the_browser(app, "Models")
    j.step_as_the_browser(app, "riseup.models", root, 1)  # opened on ⑤; ① holds the round's choice
    assert not j.keyed_widgets(app)[j.models_key("classification.inner", root)].proto.set_value
    j.run_as_the_browser(app)
    assert j.keyed_widgets(app)[j.models_key("classification.inner", root)].value is None  # lost, as seen in the app
