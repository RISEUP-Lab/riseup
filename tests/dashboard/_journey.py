"""What the Study design and Models tests share: the app run headless, its words, its widgets, and small roots.

The roots are written by the project's own fixtures and runners: the stranger root of ``tests/viz/_fixtures.py``
with a session-mode label file and a frozen split (:func:`labelled_root`), made by ``riseup.run.labels`` and
``riseup.run.split`` as the page would make them.
"""

from __future__ import annotations

import json
import pathlib
import sys

import pandas as pd
from streamlit.testing.v1 import AppTest

from riseup.dashboard import cli
from riseup.dashboard import state
from riseup.run import labels as labels_runner
from riseup.run import split as split_runner
from riseup.viz.views import model as model_view

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from viz import _fixtures as fx  # noqa: E402

APP = str(pathlib.Path(cli.app_script_path()))

#: The session key of the top-level tab strip (``riseup/dashboard/app.py``).
TAB_KEY = "riseup.tab"


def run(root, tab: str, *, timeout: float = 300) -> AppTest:
    """The app with ``tab`` open on ``root`` (``None``: no dataset), run once and checked for an exception."""
    app = AppTest.from_file(APP, default_timeout=timeout)
    _hold_tab(app, tab)
    if root is not None:
        app.session_state[state.ROOT_KEY] = str(root)
        app.session_state[state.FILESYSTEM_KEY] = None
    app.run()
    return ok(app)


def go(app: AppTest, tab: str) -> AppTest:
    """Open another tab in the same session, as a click on the strip does."""
    _hold_tab(app, tab)
    app.run()
    return ok(app)


def _hold_tab(app: AppTest, tab: str) -> None:
    """Keep ``tab`` open on every later run of ``app``.

    AppTest sends the values of the widgets it holds, and the tab strip is a block to it, not a widget, so a
    widget's ``.run()`` would otherwise reopen the tab the session began on. The strip's key is set before each
    run instead, as a reader's click sets it. :func:`release_tab` lets go, for a test of what moves the strip itself.
    """
    app.session_state[TAB_KEY] = tab
    if getattr(app, "_held_tab", None) is None:
        original = app._run

        def _run(widget_state=None, timeout=None):
            if app._held_tab is not None:
                app.session_state[TAB_KEY] = app._held_tab
            return original(widget_state, timeout)

        app._run = _run
    app._held_tab = tab


def release_tab(app: AppTest) -> AppTest:
    """Stop holding a tab open (:func:`_hold_tab`), so the next run shows what a button did to the strip."""
    app._held_tab = None
    return app


def ok(app: AppTest) -> AppTest:
    assert not app.exception, app.exception
    return app


#: The widgets :func:`as_the_browser_shows` knows the browser's default of: every kind a choice is kept in.
_SHOWN_KINDS: tuple[str, ...] = ("radio", "selectbox", "multiselect", "checkbox", "toggle", "text_input", "text_area",
                                 "number_input")


def keyed_widgets(app: AppTest) -> dict:
    """The keyed widgets of the last run, by key (those :func:`as_the_browser_shows` reasons about)."""
    return {w.key: w for kind in _SHOWN_KINDS for w in getattr(app, kind) if w.key}


def _default_state(widget):
    """What a browser sends for ``widget`` when it shows the widget's default: its default option's label (none
    chosen: no value), its default options' labels, its default tick, or its default text or number."""
    from streamlit.proto.WidgetStates_pb2 import WidgetState

    state = WidgetState()
    state.id = widget.id
    proto = widget.proto
    if widget.type in ("radio", "selectbox"):
        if proto.HasField("default"):
            state.string_value = widget.options[proto.default]
    elif widget.type == "multiselect":
        state.string_array_value.data[:] = [widget.options[i] for i in proto.default]
    elif widget.type in ("checkbox", "toggle"):
        state.bool_value = proto.default
    elif widget.type in ("text_input", "text_area"):
        if proto.HasField("default"):
            state.string_value = proto.default
    elif proto.HasField("default"):  # number_input
        if proto.data_type == proto.INT:
            state.int_value = int(proto.default)
        else:
            state.double_value = proto.default
    return state


def _hold_at(widget, state) -> None:
    """Make ``widget`` send ``state`` on the next run, as a browser would (AppTest sends the server's value), until
    the test sets it (a reader's own interaction)."""
    untouched = widget._value

    class Shown(type(widget)):
        @property
        def _widget_state(self):
            return state if self._value is untouched else super()._widget_state

    widget.__class__ = Shown


def as_the_browser_shows(app: AppTest, before: set) -> list[str]:
    """Hold each widget as a browser would after the last run, so the next ``run`` sends what a reader's would.

    AppTest keeps the value the server computed; a browser does not. Streamlit tells it a widget's value only when
    that value was set during the run that drew it (``proto.set_value``); a widget it draws for the first time
    (its key not in ``before``, the keys of the run before) without that flag shows its default, and the next rerun
    sends that default back (:func:`_default_state`: a radio's or selectbox's default option or none, a
    multiselect's default options, a checkbox's or toggle's default tick, a text's or number's default). Here such a
    widget is held at its default. Returns the keys so held.
    """
    held = []
    for key, widget in keyed_widgets(app).items():
        if key in before or widget.proto.set_value:
            continue
        _hold_at(widget, _default_state(widget))
        held.append(key)
    return held


def run_as_the_browser(app: AppTest, tab: str | None = None) -> AppTest:
    """One run as a reader's browser makes it: ``tab`` opened (``None``: the same tab, a click elsewhere), then each
    widget held as the browser shows it after that run (:func:`as_the_browser_shows`)."""
    before = set(keyed_widgets(app))
    if tab is not None:
        _hold_tab(app, tab)
    app.run()
    ok(app)
    as_the_browser_shows(app, before)
    return app


def by_key(elements, key):
    return next(e for e in elements if e.key == key)


def has_key(elements, key) -> bool:
    return any(e.key == key for e in elements)


def step(app: AppTest, prefix: str, root, number: int) -> AppTest:
    """Open step ``number`` of the tab of ``prefix`` (the end view: one past its last step), as a click on its button
    in the step bar does (``riseup.dashboard.steps.bar``), and run."""
    from riseup.dashboard import steps as steps_ui

    by_key(app.button, steps_ui.button_key(prefix, str(root), number)).click().run()
    return ok(app)


def step_as_the_browser(app: AppTest, prefix: str, root, number: int) -> AppTest:
    """:func:`step`, the run made as a reader's browser makes it (:func:`run_as_the_browser`)."""
    from riseup.dashboard import steps as steps_ui

    by_key(app.button, steps_ui.button_key(prefix, str(root), number)).click()
    return run_as_the_browser(app)


def models_values_as_the_browser(app: AppTest, root, expected, *, flagged: bool = False) -> dict:
    """The Models tab's values for the key names of ``expected`` (:func:`models_key`), read step by step, since one
    step is on screen at a time: each step that can be opened is opened as a browser does, ① to ⑤, and the tab is
    left on the last one. A name no step draws reads ``"<not drawn>"``. ``flagged``: each widget read must be drawn
    with its value flagged for the browser (``proto.set_value``)."""
    from riseup.dashboard import steps as steps_ui

    out = {name: "<not drawn>" for name in expected}
    for number in range(1, 6):
        if by_key(app.button, steps_ui.button_key("riseup.models", str(root), number)).disabled:
            continue
        widgets = keyed_widgets(step_as_the_browser(app, "riseup.models", root, number))
        for name in expected:
            if models_key(name, root) in widgets:
                out[name] = widgets[models_key(name, root)].value
                assert not flagged or widgets[models_key(name, root)].proto.set_value, name
    return out


def design_values_as_the_browser(app: AppTest, root, expected, *, flagged: bool = False) -> dict:
    """The Study design tab's values for the key names of ``expected`` (:func:`design_key`), read step by step, since
    one step is on screen at a time: each step that can be opened is opened as a browser does, ① to ⑥, and the tab
    is left on the last one opened. A name no step draws reads ``"<not drawn>"``. ``flagged``: each widget read must
    be drawn with its value flagged for the browser (``proto.set_value``)."""
    from riseup.dashboard import steps as steps_ui

    out = {name: "<not drawn>" for name in expected}
    for number in range(1, DESIGN_END):
        if by_key(app.button, steps_ui.button_key("riseup.design", str(root), number)).disabled:
            continue
        widgets = keyed_widgets(step_as_the_browser(app, "riseup.design", root, number))
        for name in expected:
            if design_key(name, root) in widgets:
                out[name] = widgets[design_key(name, root)].value
                assert not flagged or widgets[design_key(name, root)].proto.set_value, name
    return out


def texts(app: AppTest) -> str:
    parts = [m.value for m in app.markdown] + [e.value for e in app.info] + [e.value for e in app.warning] + \
        [e.value for e in app.success] + [e.value for e in app.error] + [c.value for c in app.caption] + \
        [e.label for e in app.expander]
    return "\n".join(str(p) for p in parts)


#: Study design's end view, *Your study*, as the step bar numbers it: one past its six steps.
DESIGN_END: int = 7


def design_step(app: AppTest, root, number: int) -> AppTest:
    """Open step ``number`` of the Study design tab (① to ⑥; :data:`DESIGN_END`: its end view, *Your study*), as a
    click on the step bar does; nothing where it is the step on screen."""
    if design_step_open(app, root) == number:
        return ok(app)
    return step(app, "riseup.design", root, number)


def design_step_open(app: AppTest, root) -> int | None:
    """The step Study design showed on ``root`` at its last run (:data:`DESIGN_END`: its end view); ``None`` where
    the tab has not been drawn."""
    key = f"riseup.design::step.{root}"
    return app.session_state[key] if key in app.session_state else None


def design_missing(app: AppTest, root):
    """What Study design last stored as still to choose on ``root`` (``study_design.missing``): a tuple of
    ``view.Missing``, ``()`` where nothing is, ``None`` where the tab was not drawn (or an experiment was opened
    since)."""
    key = f"riseup.design::missing.{root}"
    return app.session_state[key] if key in app.session_state else None


def design_steps(app: AppTest, root) -> list:
    """Study design's steps and its end view as the bar was last given them (``view.design_steps``, then
    ``view.end_step``), read back from the bar's buttons: each one's number, whether it can be opened, and whether it
    is the step on screen. The ``Step`` objects themselves are the view's, tested there."""
    from riseup.dashboard import steps as steps_ui

    out = []
    for number in range(1, DESIGN_END + 1):
        button = by_key(app.button, steps_ui.button_key("riseup.design", str(root), number))
        out.append({"number": number, "open": not button.disabled, "current": button.proto.type == "primary"})
    return out


def _design_end(app: AppTest) -> AppTest:
    """Open Study design's end view where the tab is open on another step and the end view can be opened, so what the
    end view draws (the summary, the last line) can be read; nothing otherwise."""
    from riseup.dashboard import steps as steps_ui

    if TAB_KEY not in app.session_state or app.session_state[TAB_KEY] != "Study design":
        return app
    if state.ROOT_KEY not in app.session_state or app.session_state[state.ROOT_KEY] is None:
        return app
    root = app.session_state[state.ROOT_KEY]
    key = steps_ui.button_key("riseup.design", str(root), DESIGN_END)
    if design_step_open(app, root) == DESIGN_END or not has_key(app.button, key):
        return app
    if by_key(app.button, key).disabled:
        return app
    return step(app, "riseup.design", root, DESIGN_END)


def summary(app: AppTest):
    """The study's summary as the page draws it (``study_design.render_summary``): the section that opens and closes,
    labelled "Your study"; ``None`` where none is drawn. On Study design it is on the end view, which is opened first
    where it can be."""
    from riseup.viz.views import study_design as view

    _design_end(app)
    return next((e for e in app.expander if e.label == view.SUMMARY_HEADING), None)


def summary_lines(app: AppTest) -> list[str]:
    """The summary's lines, each labelled in bold by its name (``**Labels**: ...``); ``[]`` where none is drawn."""
    drawn = summary(app)
    return [] if drawn is None else [line for m in drawn.markdown for line in m.value.split("\n\n")]


def summary_open(app: AppTest) -> bool:
    """Whether the summary's section is drawn open."""
    return bool(summary(app).proto.expanded)


def missing_box(app: AppTest):
    """The yellow box listing what the study still needs (``study_design.render_missing``); ``None`` where none is
    drawn."""
    from riseup.viz.views import study_design as view

    leads = (view.MISSING_LEAD, view.MISSING_LEAD_ON_MODELS)
    return next((w for w in app.warning if w.value.startswith(leads)), None)


def designed_box(app: AppTest):
    """Study design's last line, the success box saying the study is designed, on its end view, which is opened
    first where it can be; ``None`` where it is not drawn."""
    _design_end(app)
    return next((s for s in app.success if "The study is designed" in s.value), None)


def drawn_just_above(app: AppTest, first, then) -> bool:
    """Whether the element ``first`` is drawn right above the element ``then``, nothing between them; ``first`` may
    be a block, such as an expander, whose contents are drawn inside it."""
    nodes = list(app.main)
    at = next(i for i, node in enumerate(nodes) if node is first)
    after = at + len(list(first)) if hasattr(first, "children") else at + 1
    return after < len(nodes) and nodes[after] is then


def design_key(name: str, root) -> str:
    return f"riseup.design.{name}.{root}"


def analysis_key(analysis: str, root) -> str:
    """The key of ①'s radio offering ``analysis``: those that learn from labels, or those that learn without them."""
    return design_key("analysis.unlabelled" if analysis == "clustering" else "analysis", root)


def models_key(name: str, root) -> str:
    return f"riseup.models.{name}.{root}"


def models_step(app: AppTest, root, number: int) -> AppTest:
    """Open step ``number`` of the Models tab (① to ⑤), as a click on the step bar does."""
    return step(app, "riseup.models", root, number)


def _launch_button(root, name: str) -> str:
    return f"riseup.models.do.{name}.{root}"


def launch_step(app: AppTest, root) -> AppTest:
    """Models ⑤, *Check and launch*, opened unless it is the step on screen. Opening it runs the checks: the
    loaders' check and, on a local root, the runner's dry run (a few seconds, in its own process)."""
    if has_key(app.button, _launch_button(root, "save")) or has_key(app.text_input, models_key("name", root)):
        return ok(app)
    return models_step(app, root, 5)


def checklist(app: AppTest, state: str) -> list[str]:
    """The lines of ⑤'s checklist in ``state`` (``models_view.CHECK_PASSED``, ``CHECK_WAITING``, ``CHECK_NOTICE``,
    ``CHECK_REFUSED``, ``CHECK_NOTE``), without the icon and the state's word."""
    from riseup.viz.views import models_view

    lead = f"{models_view.CHECKLIST_ICONS[state]} {models_view.CHECKLIST_LEADS[state]}"
    return [m.value[len(lead):] for m in app.markdown if m.value.startswith(lead)]


def checks_pass(app: AppTest, root) -> AppTest:
    """Open ⑤ and hold that the loaders accept the composed experiment (the live check, a line of the checklist:
    there is no Check button)."""
    from riseup.viz.views import models_view

    launch_step(app, root)
    assert models_view.SETTINGS_PASSED in checklist(app, models_view.CHECK_PASSED), texts(app)
    return app


def plan_of(app: AppTest, root) -> dict | None:
    """The plan ⑤ made by itself for the experiment on the page (the runner's dry run's ``plan``: there is no Plan
    button), ⑤ opened first; ``None`` where the dry run was refused or was not made."""
    launch_step(app, root)
    kept = app.session_state[f"riseup.models::planned.{root}"] if (
        f"riseup.models::planned.{root}" in app.session_state) else None
    if not kept or kept["done"].exit_code != 0:
        return None
    return (kept["done"].outcome or {}).get("plan") or {}


def _name_and_tick(app: AppTest, root, name: str | None, replace: bool) -> None:
    from riseup.viz.views import models_view

    launch_step(app, root)
    if name is not None:
        by_key(app.text_input, models_key("name", root)).set_value(name).run()
    if replace:
        next(c for c in ok(app).checkbox if c.label == models_view.REPLACE_LABEL).check().run()


def save(app: AppTest, root, name: str | None = None, *, replace: bool = False) -> AppTest:
    """Models ⑤ ▸ *Save without launching*: open ⑤, give the experiment ``name`` (unless ``None``: the name in the
    box), tick *Replace* where asked (``replace``), and save."""
    _name_and_tick(app, root, name, replace)
    by_key(ok(app).button, _launch_button(root, "save")).click().run()
    return ok(app)


def launch(app: AppTest, root, name: str | None = None, *, replace: bool = False) -> AppTest:
    """Models ⑤ ▸ *Launch*, which saves first: open ⑤, give the experiment ``name`` (unless ``None``), tick *Replace*
    where asked, and launch. The run is started detached, as in the app."""
    _name_and_tick(app, root, name, replace)
    by_key(ok(app).button, _launch_button(root, "launch")).click().run()
    return ok(app)


def choose_model(app: AppTest, root, kind: str, model: str) -> AppTest:
    """Models ② ▸ Add a model, in its two steps: its kind (``none``: a
    trivial baseline, ``table``: classical machine learning, ``array``: deep learning), then the model, by its registry
    key. Opens step ② first."""
    models_step(app, root, 2)
    by_key(app.radio, models_key("add.kind", root)).set_value(kind).run()
    by_key(ok(app).selectbox, models_key(f"add.model.{kind}", root)).select(model).run()
    return ok(app)


def pick_features(app: AppTest, root, model: str, store: str, families=("descriptive",)) -> AppTest:
    """A table model's feature set and the families it reads (the multiselect is keyed by the set: each set offers
    the families it can compute)."""
    by_key(app.selectbox, models_key(f"add.store.{model}", root)).select(store).run()
    by_key(ok(app).multiselect, models_key(f"add.families.{model}.{store}", root)).set_value(list(families)).run()
    return ok(app)


def labelled_root(tmp_path: pathlib.Path, *, split: bool = True, without_windows: int = 0,
                  sex_column: bool = False) -> pathlib.Path:
    """The stranger root with a session-mode label file ``z`` (states ``a``, ``b``) and a frozen split ``mine_v1``.

    ``without_windows``: that many of the last people's label rows name a recording session the store does not hold
    (``ses-09``), so they are dealt into the split, hold a category, and have no window in any study.
    ``sex_column``: a second category column, ``geschlecht``, which a model of a study labelled by ``zustand`` may read.
    """
    root = fx.write_root(tmp_path / "nk", n_participants=12)
    people = pd.read_parquet(root / "participants.parquet")[["participant_id"]]
    people["session_id"] = pd.array(["ses-01"] * (len(people) - without_windows) + ["ses-09"] * without_windows,
                                    dtype="string")
    people["zustand"] = pd.array(["a", "b"] * (len(people) // 2), dtype="string")
    dictionary = {"zustand": {"Levels": {"a": "Erste", "b": "Zweite"}}}
    if sex_column:
        people["geschlecht"] = pd.array(["f", "m"] * (len(people) // 2), dtype="string")
        dictionary["geschlecht"] = {"Levels": {"f": "Weiblich", "m": "Maennlich"}}
    people.to_parquet(root / "participants.parquet", index=False)
    (root / "participants.json").write_text(json.dumps(dictionary), encoding="utf-8", newline="\n")
    assert labels_runner.main(model_view.labels_argv(root, labelling="z", column="zustand", mode="session")) == 0
    if split:
        assert split_runner.main(model_view.split_argv(root, name="mine_v1", n_folds=3, stratify_labelling="z")) == 0
    return root


def pick_groups(app: AppTest, root, labelling: str, categories, positive: str | None = None) -> AppTest:
    """Study design ② ▸ the categories the model tells apart, each its own group, and the one a high score points
    to. Opens step ② first."""
    design_step(app, root, 2)
    by_key(app.multiselect, design_key(f"groups.picked.{labelling}", root)).set_value(list(categories)).run()
    if positive is not None:
        by_key(app.selectbox, design_key("positive", root)).select(positive).run()
    return ok(app)


def design_up_to(app: AppTest, root, number: int, *, labelling: str = "z", categories=("a", "b"),
                 positive: str | None = "b", level: str = "session") -> AppTest:
    """Study design's steps before ``number`` answered for a classification, as :func:`design_classification`
    answers them (the label file ``labelling`` with ``categories`` as its groups, one-day windows set by hand, results
    per ``level``), then step ``number`` opened: a later step opens only once those before it are answered."""
    design_step(app, root, 1)
    by_key(app.radio, design_key("analysis", root)).set_value("classification").run()
    if number > 2:
        design_step(ok(app), root, 2)
        by_key(app.selectbox, design_key("labelling", root)).select(labelling).run()
        pick_groups(app, root, labelling, list(categories), positive=positive)
    if number > 3:
        set_windows_by_hand(app, root)
    if number > 4:
        set_level(app, root, level)
    return design_step(ok(app), root, number)


def design_clustering_up_to(app: AppTest, root, number: int, *, level: str = "participant") -> AppTest:
    """Study design's steps before ``number`` answered for a clustering of everyone with recordings (one-day windows
    set by hand, results per ``level``), then step ``number`` opened."""
    design_step(app, root, 1)
    by_key(app.radio, design_key("analysis.unlabelled", root)).set_value("clustering").run()
    if number > 2:
        design_step(ok(app), root, 2)
        by_key(app.radio, design_key("cl.who", root)).set_value("everyone").run()
    if number > 3:
        set_windows_by_hand(app, root)
    if number > 4:
        set_level(app, root, level)
    return design_step(ok(app), root, number)


def design_classification(app: AppTest, root, *, level: str = "session", design: str = "hold_out") -> AppTest:
    """Study design filled in on :func:`labelled_root`, step by step: the two categories of ``z`` as two groups,
    one-day windows set by hand, results per ``level``; the dataset used by ``design`` (Hold-out unless said), on the
    split ``mine_v1``, a number of people chosen for each group. The tab is left on its last step, ⑥."""
    design_up_to(app, root, 5, level=level)
    use_dataset(app, root, design, split="mine_v1", recruitment="none")
    return ok(app)


def use_dataset(app: AppTest, root, design: str, *, split: str | None = None,
                recruitment: str | None = None) -> AppTest:
    """Study design ⑤: how the dataset is used (a design: ``hold_out``,
    ``nested_cross_validation`` or ``describe``) and the split; then ⑥, how the people were recruited where a label
    file is read (asked only then: where ⑥ is not needed, or cannot be opened yet, it is left alone). Opens step ⑤
    first, then ⑥."""
    from riseup.dashboard import steps as steps_ui

    k = lambda name: design_key(name, root)  # noqa: E731
    design_step(app, root, 5)
    by_key(app.radio, k("used")).set_value(design).run()
    if split is not None:
        by_key(ok(app).selectbox, k("split")).select(split).run()
    if recruitment is not None and not by_key(ok(app).button,
                                              steps_ui.button_key("riseup.design", str(root), 6)).disabled:
        design_step(app, root, 6)
        by_key(app.radio, k("representative")).set_value(recruitment).run()
    return ok(app)


def choose_cutoff(app: AppTest, root, answer: str, *, value: float | None = None, objective: str | None = None,
                  analysis: str = "classification") -> AppTest:
    """Models ③: where the cut-off between the two groups comes from (``none``, ``fixed``,
    ``train_prevalence`` or ``tuned``), with the number a stated one needs or what a chosen one makes largest. Opens
    step ③ first."""
    models_step(app, root, 3)
    by_key(app.radio, models_key(f"{analysis}.cutoff", root)).set_value(answer).run()
    if value is not None:
        by_key(ok(app).number_input, models_key(f"{analysis}.cutoff_value", root)).set_value(value).run()
    if objective is not None:
        by_key(ok(app).selectbox, models_key(f"{analysis}.cutoff_objective", root)).select(objective).run()
    return ok(app)


def levels_asked(app: AppTest, root) -> list[str]:
    """Study design ④'s options where it asks, in the page's words; ``[]`` where one level is stated instead. Opens
    step ④ first."""
    design_step(app, root, 4)
    key = design_key("level", root)
    return list(by_key(app.radio, key).options) if has_key(app.radio, key) else []


def set_level(app: AppTest, root, level: str) -> AppTest:
    """Study design ④: results per ``level``, chosen where the page asks; where it offers one level only, it states
    that level and sets it, which must then be ``level``. Opens step ④ first."""
    design_step(app, root, 4)
    key = design_key("level", root)
    if has_key(app.radio, key):
        by_key(app.radio, key).set_value(level).run()
        return ok(app)
    from riseup.viz.views import study_design as view

    said = {"participant": "Each result describes one person", "session": "Each result describes one recording"}
    assert said[level] in texts(app), texts(app)
    assert all(not m.value.startswith(view.single_level_words(None, label_mode=None)) for m in app.info)
    return ok(app)


def set_windows_by_hand(app: AppTest, root, *, epoch_length_s: int = 60, length: int = 1, step_size: int = 1,
                        max_gap_days: int = 0) -> AppTest:
    """Study design ③: the four window settings set by hand (after the choice of where they come from, where the
    dataset has a feature set to offer). Opens step ③ first."""
    k = lambda name: design_key(name, root)  # noqa: E731
    design_step(app, root, 3)
    if has_key(app.radio, k("unit_source")):
        by_key(app.radio, k("unit_source")).set_value("by_hand").run()
    by_key(app.selectbox, k("unit.epoch_length_s")).select(epoch_length_s).run()
    for name, value in (("length", length), ("step_size", step_size), ("max_gap_days", max_gap_days)):
        by_key(app.number_input, k(f"unit.{name}")).set_value(value).run()
    return ok(app)


def use_feature_set(app: AppTest, root, slug: str) -> AppTest:
    """Study design ③: a feature set's windows. Opens step ③ first."""
    k = lambda name: design_key(name, root)  # noqa: E731
    design_step(app, root, 3)
    by_key(app.radio, k("unit_source")).set_value("feature_set").run()
    by_key(app.selectbox, k("unit_set")).select(slug).run()
    return ok(app)


def e4_shaped_root(base: pathlib.Path) -> pathlib.Path:
    """An E4-shaped root: visits (two 21-day recording sessions per person, weeks apart), a participants file with a
    row per visit, and a steps feature set.

    Built from the kept-models fixture (``tests/models/_kept_root``: its store, its feature set, its split
    ``kept_v1`` and its span label file ``mood``), with the participants file rewritten as a study's per-visit
    file is: ``session_id`` and a made-up score ``punkte`` that differs between a person's visits.
    """
    from tests.models import _kept_root as kr

    root = kr.write_root(base / "e4")
    kr.build_features(root)
    people = pd.read_parquet(root / "participants.parquet")
    rows = [{"participant_id": r.participant_id, "session_id": session, "age": r.age, "sex": r.sex,
             "punkte": float(5 + (3 * i + 11 * v) % 25)}
            for i, r in enumerate(people.itertuples(index=False)) for v, session in enumerate(("ses-1", "ses-2"))]
    pd.DataFrame(rows).astype({"participant_id": "string", "session_id": "string", "sex": "string"}).to_parquet(
        root / "participants.parquet", index=False)
    (root / "participants.json").write_text(json.dumps({
        "punkte": {"Description": "a made-up score, taken at each visit", "Format": "number"}}), encoding="utf-8", newline="\n")
    return root
