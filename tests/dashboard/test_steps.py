"""``riseup.dashboard.steps``: the step bar and *Back*/*Next*, drawn for a toy tab and clicked.

The toy tab is a small script (``_toy``) doing what a tab with steps does on every run: read the stored step, ask
``viz.views.steps.current`` which one to show, store it, draw the bar, the step and the footer. Its steps are put in
the session by the test, so each test says only which states it draws.
"""

from __future__ import annotations

import sys

import pytest
from streamlit.material_icon_names import ALL_MATERIAL_ICONS
from streamlit.testing.v1 import AppTest

from riseup.dashboard import steps as steps_ui
from riseup.viz.views import steps as steps_view
from riseup.viz.views.steps import DONE, NOT_NEEDED, OPTIONAL, TODO, Step
from tests.dashboard import _journey as j

PREFIX = "toy.tab"
ROOT = "/data/toy"
KEY = steps_ui.step_key(PREFIX, ROOT)


@pytest.fixture(autouse=True)
def _main_module_restored():
    """``AppTest`` leaves its script as ``__main__``; a process spawned by a later test would run it again."""
    main = sys.modules["__main__"]
    yield
    sys.modules["__main__"] = main


def _toy():
    import streamlit as st

    from riseup.dashboard import steps as steps_ui
    from riseup.viz.views import steps as steps_view

    steps = st.session_state["toy.steps"]
    end = st.session_state.get("toy.end")
    key = steps_ui.step_key("toy.tab", "/data/toy")
    current = steps_view.current(steps, st.session_state.get(key), has_end=end is not None)
    st.session_state[key] = current
    steps_ui.bar(steps, prefix="toy.tab", root="/data/toy", current=current, end=end)
    with st.container(border=True):
        st.markdown(f"On step {current}")
        st.button("Go to step 1", key="toy.go_to", on_click=steps_ui.go, args=("toy.tab", "/data/toy", 1))
    steps_ui.footer(steps, prefix="toy.tab", root="/data/toy", current=current, has_end=end is not None,
                    end_title=None if end is None else end.title)


#: The first line under a button, done and still to choose: the state's icon, then its word.
DONE_LINE = ":green[:material/check_circle: Done]"
TODO_LINE = ":orange[:material/radio_button_unchecked: To choose]"


def _steps(*states: str, reasons: dict[int, str] | None = None) -> list[Step]:
    reasons = reasons or {}
    return [Step(n, f"Step {n}", state, answer="chosen" if state == DONE else None, reason=reasons.get(n))
            for n, state in enumerate(states, start=1)]


def _drawn(steps: list[Step], *, end: Step | None = None, stored: int | None = None) -> AppTest:
    app = AppTest.from_function(_toy, default_timeout=60)
    app.session_state["toy.steps"] = steps
    if end is not None:
        app.session_state["toy.end"] = end
    if stored is not None:
        app.session_state[KEY] = stored
    app.run()
    return j.ok(app)


def _again(app: AppTest, steps: list[Step]) -> AppTest:
    """The tab run again with its steps' states changed (an answer given on the step on screen)."""
    app.session_state["toy.steps"] = steps
    app.run()
    return j.ok(app)


def _button(app: AppTest, number: int):
    return j.by_key(app.button, steps_ui.button_key(PREFIX, ROOT, number))


def _on(app: AppTest) -> int:
    return app.session_state[KEY]


def _type(button) -> str:
    return button.proto.type


# --- the bar ----------------------------------------------------------------------------------------------------


def test_the_bar_draws_a_button_per_step_keyed_by_its_number_and_the_dataset():
    app = _drawn(_steps(DONE, TODO, TODO))
    under = {steps_ui.back_key(PREFIX, ROOT), steps_ui.next_key(PREFIX, ROOT), "toy.go_to"}
    assert [b.key for b in app.button if b.key not in under] == [f"{PREFIX}.do.step.{n}.{ROOT}" for n in (1, 2, 3)]


def test_the_step_on_screen_is_primary_and_the_others_tertiary():
    app = _drawn(_steps(DONE, TODO, TODO))
    assert _on(app) == 2
    assert [_type(_button(app, n)) for n in (1, 2, 3)] == ["tertiary", "primary", "tertiary"]
    assert _button(app, 2).label.startswith("**")  # marked in bold too, not by colour alone


def test_a_step_after_one_still_to_choose_cannot_be_opened_and_its_tooltip_says_why():
    app = _drawn(_steps(DONE, TODO, TODO, reasons={2: "the groups", 3: "the windows"}))
    assert [_button(app, n).disabled for n in (1, 2, 3)] == [False, False, True]
    assert _button(app, 3).help == "the windows"


def test_a_step_not_needed_cannot_be_opened_even_where_reachable():
    app = _drawn(_steps(DONE, NOT_NEEDED, TODO, reasons={2: "no label file is read"}))
    assert _button(app, 2).disabled and _button(app, 2).help == "no label file is read"
    assert not _button(app, 3).disabled


def test_each_button_has_its_state_then_its_answer_under_it_and_the_bar_says_the_legend_and_the_progress():
    app = _drawn(_steps(DONE, OPTIONAL, NOT_NEEDED, TODO, reasons={3: "nothing to ask"}))
    captions = [c.value for c in app.caption]
    # Two lines under a step with an answer (or, not needed, its reason), one under the others.
    assert captions[:6] == [DONE_LINE, "chosen", ":gray[:material/add_circle: Optional]",
                            ":gray[:material/do_not_disturb_on: Not needed]", "nothing to ask", TODO_LINE]
    assert captions[6] == f"1 of 2 needed steps done. {steps_view.LEGEND}"
    assert _button(app, 1).label == "① Step 1"  # the state's icon is under the button, never on it
    assert not any(":material/" in _button(app, n).label for n in (1, 2, 3, 4))


def test_a_step_s_own_words_replace_its_state_s_on_the_first_line():
    steps = [Step(1, "Step 1", DONE, answer="chosen"), Step(2, "Launch", TODO, words="To check")]
    captions = [c.value for c in _drawn(steps).caption]
    assert captions[:3] == [DONE_LINE, "chosen", ":orange[:material/radio_button_unchecked: To check]"]


def test_the_lines_under_a_button_are_centred_by_streamlit_and_the_legend_is_not(monkeypatch):
    """``AppTest`` drops the alignment (it keeps the caption's own message, and the alignment rides on the element
    around it), so the calls are recorded: every line under a button asks ``text_alignment="center"``."""
    import streamlit as st

    asked: list[tuple[str, str | None]] = []
    caption = st.caption

    def recording(body, *args, **kwargs):
        asked.append((body, kwargs.get("text_alignment")))
        return caption(body, *args, **kwargs)

    monkeypatch.setattr(st, "caption", recording)
    _drawn(_steps(DONE, TODO))
    assert asked == [(DONE_LINE, "center"), ("chosen", "center"), (TODO_LINE, "center"),
                     (f"1 of 2 needed steps done. {steps_view.LEGEND}", None)]


def test_a_click_on_the_bar_moves_the_step_on_screen():
    app = _drawn(_steps(DONE, DONE, TODO))
    assert _on(app) == 3
    _button(app, 1).click().run()
    assert _on(j.ok(app)) == 1
    assert _type(_button(app, 1)) == "primary" and _type(_button(app, 3)) == "tertiary"
    assert any(m.value == "On step 1" for m in app.markdown)


def test_the_journey_helper_clicks_the_bar():
    app = _drawn(_steps(DONE, DONE, TODO))
    assert _on(j.step(app, PREFIX, ROOT, 2)) == 2


def test_the_step_on_screen_stays_when_it_becomes_settled_and_moves_when_an_earlier_one_reopens():
    app = _drawn(_steps(DONE, TODO, TODO))
    assert _on(_again(app, _steps(DONE, DONE, TODO))) == 2  # sticky: the reader reads ②'s messages first
    assert _on(_again(app, _steps(TODO, DONE, TODO))) == 1  # ② no longer reachable: ① opens


def test_an_end_numbered_anything_but_one_past_the_last_step_is_refused():
    with pytest.raises(ValueError, match="one past the last step"):
        steps_ui.bar(_steps(DONE), prefix=PREFIX, root=ROOT, current=1, end=Step(3, "Your study", DONE))


# --- the end view -----------------------------------------------------------------------------------------------


def test_the_end_view_has_its_own_button_without_a_number_and_opens_once_every_step_is_settled():
    app = _drawn(_steps(DONE, NOT_NEEDED), end=Step(3, "Your study", DONE, answer="ready"))
    assert _on(app) == 3
    assert _button(app, 3).label == "**Your study**"
    assert _type(_button(app, 3)) == "primary" and not _button(app, 3).disabled


def test_the_end_view_cannot_be_opened_while_a_step_is_still_to_choose():
    app = _drawn(_steps(DONE, TODO), end=Step(3, "Your study", TODO))
    assert _button(app, 3).disabled


def test_an_end_view_the_library_refuses_opens_with_the_refusal_as_its_tooltip():
    app = _drawn(_steps(DONE, DONE), end=Step(3, "Your study", TODO, reason="The library refuses the study."))
    assert _on(app) == 3 and not _button(app, 3).disabled
    assert _button(app, 3).help == "The library refuses the study."


# --- Back and Next ----------------------------------------------------------------------------------------------


def test_next_waits_until_the_step_on_screen_is_settled_and_back_is_absent_on_the_first_step():
    app = _drawn(_steps(TODO, TODO, reasons={1: "the analysis"}))
    following = j.by_key(app.button, steps_ui.next_key(PREFIX, ROOT))
    assert following.label == "Next: Step 2" and following.disabled and following.help == "the analysis"
    assert _type(following) == "primary"
    assert not j.has_key(app.button, steps_ui.back_key(PREFIX, ROOT))
    _again(app, _steps(DONE, TODO))
    assert _on(app) == 1  # settled, and still on screen
    following = j.by_key(app.button, steps_ui.next_key(PREFIX, ROOT))
    assert not following.disabled
    following.click().run()
    assert _on(j.ok(app)) == 2
    assert j.by_key(app.button, steps_ui.back_key(PREFIX, ROOT)).label == "Back: Step 1"


def test_back_and_next_skip_a_step_not_needed():
    app = _drawn(_steps(DONE, NOT_NEEDED, TODO), stored=1)
    assert j.by_key(app.button, steps_ui.next_key(PREFIX, ROOT)).label == "Next: Step 3"
    j.by_key(app.button, steps_ui.next_key(PREFIX, ROOT)).click().run()
    assert _on(j.ok(app)) == 3
    assert j.by_key(app.button, steps_ui.back_key(PREFIX, ROOT)).label == "Back: Step 1"
    j.by_key(app.button, steps_ui.back_key(PREFIX, ROOT)).click().run()
    assert _on(j.ok(app)) == 1


def test_the_last_step_has_no_next_without_an_end_view():
    app = _drawn(_steps(DONE, TODO))
    assert _on(app) == 2
    assert not j.has_key(app.button, steps_ui.next_key(PREFIX, ROOT))


def test_next_on_the_last_step_names_the_end_view_and_opens_it():
    app = _drawn(_steps(DONE, DONE), end=Step(3, "Your study", DONE), stored=2)
    following = j.by_key(app.button, steps_ui.next_key(PREFIX, ROOT))
    assert following.label == "Next: Your study"
    following.click().run()
    assert _on(j.ok(app)) == 3
    assert not j.has_key(app.button, steps_ui.next_key(PREFIX, ROOT))
    assert j.by_key(app.button, steps_ui.back_key(PREFIX, ROOT)).label == "Back: Step 2"


def test_an_end_title_for_a_tab_with_no_end_view_is_refused():
    with pytest.raises(ValueError, match="no end view"):
        steps_ui.footer(_steps(DONE), prefix=PREFIX, root=ROOT, current=1, has_end=False, end_title="Your study")


# --- back up to the bar after a button under it -----------------------------------------------------------------


def _scripts(app: AppTest) -> list:
    """The ``st.html`` elements on the page (``AppTest`` has no class for them): the bar's script, where drawn."""
    return list(app.get("html"))


def _scroll_marked(app: AppTest) -> bool:
    return steps_ui.scroll_key(PREFIX, ROOT) in app.session_state


def test_next_back_and_a_go_to_button_scroll_to_the_bar_once_and_the_bar_s_own_buttons_never():
    app = _drawn(_steps(DONE, DONE, TODO), stored=1)
    assert not _scripts(app) and not _scroll_marked(app)  # the first run: nothing moved the step
    j.by_key(app.button, steps_ui.next_key(PREFIX, ROOT)).click().run()
    assert _on(j.ok(app)) == 2
    [script] = _scripts(app)  # one script, on the run the step moved
    assert script.proto.unsafe_allow_javascript and not _scroll_marked(app)  # the mark is gone: one run only
    assert ".st-key-toy-tab-steps" in script.proto.body and "scrollIntoView" in script.proto.body
    app.run()  # any other run (a choice made on the step): no script, the page stays where the reader is
    assert _on(j.ok(app)) == 2 and not _scripts(app)
    j.by_key(app.button, steps_ui.back_key(PREFIX, ROOT)).click().run()
    assert _on(j.ok(app)) == 1 and len(_scripts(app)) == 1
    _button(app, 3).click().run()  # the bar itself: the reader is already up there
    assert _on(j.ok(app)) == 3 and not _scripts(app) and not _scroll_marked(app)
    j.by_key(app.button, "toy.go_to").click().run()  # a button on the step sending the reader to another
    assert _on(j.ok(app)) == 1 and len(_scripts(app)) == 1
    j.by_key(app.button, "toy.go_to").click().run()  # already there: nothing moved, nothing scrolls
    assert _on(j.ok(app)) == 1 and not _scripts(app) and not _scroll_marked(app)


def test_two_moves_in_a_row_draw_two_different_scripts_so_the_browser_runs_the_second():
    """The browser runs an ``st.html`` script again only where the element's text changed, and two *Next* clicks
    draw the script at the same place on two runs in a row: the step's number tells them apart."""
    app = _drawn(_steps(DONE, DONE, DONE), stored=1)
    j.by_key(app.button, steps_ui.next_key(PREFIX, ROOT)).click().run()
    [first] = _scripts(j.ok(app))
    j.by_key(app.button, steps_ui.next_key(PREFIX, ROOT)).click().run()
    [second] = _scripts(j.ok(app))
    assert _on(app) == 3 and first.proto.body != second.proto.body


def test_the_script_is_inline_fetches_nothing_and_survives_streamlit_s_sanitiser():
    body = steps_ui._SCROLL_SCRIPT.format(key=steps_ui.bar_container_key(PREFIX), margin="6rem", number=2)
    assert body.startswith("<script>") and body.endswith("</script>") and body.count("<script") == 1
    for word in ("src=", "http", "fetch", "import", "XMLHttpRequest", "eval"):
        assert word not in body
    assert "try{" in body and "catch" in body  # a failure leaves the page where it was
    # DOMPurify drops an element whose text holds "<" before a letter, "/" or "!" (it reads as markup).
    inner = body.removeprefix("<script>").removesuffix("</script>")
    assert "<" not in inner


def test_the_script_is_drawn_through_st_html_with_javascript_allowed_and_nowhere_else(monkeypatch):
    import streamlit as st

    asked: list[tuple[str, dict]] = []
    html = st.html

    def recording(body, **kwargs):
        asked.append((body, kwargs))
        return html(body, **kwargs)

    monkeypatch.setattr(st, "html", recording)
    app = _drawn(_steps(DONE, TODO), stored=1)
    assert asked == []
    j.by_key(app.button, steps_ui.next_key(PREFIX, ROOT)).click().run()
    assert _on(j.ok(app)) == 2
    assert [kwargs for _, kwargs in asked] == [{"unsafe_allow_javascript": True}]


# --- Models ⑤'s entry point, which the Models steps call ------------------------------------------------------


def test_models_check_and_launch_takes_the_arguments_the_models_steps_pass():
    import inspect

    from riseup.dashboard.tabs import models_launch

    parameters = inspect.signature(models_launch.render_step).parameters
    assert list(parameters) == ["root", "filesystem", "design", "experiment", "default_name", "fixed", "waiting"]
    assert all(parameters[name].kind is inspect.Parameter.KEYWORD_ONLY for name in ("default_name", "fixed", "waiting"))


def _launch_step():
    import streamlit as st

    from riseup.dashboard.tabs import models_launch

    models_launch.render_step(st.session_state["toy.root"], None, st.session_state["toy.design"], None,
                              default_name="z", fixed=[], waiting=st.session_state["toy.waiting"])


def test_models_check_and_launch_draws_before_the_experiment_composes_and_says_what_is_waiting(tmp_path):
    from riseup.dashboard.tabs import study_design

    task = {"task": "trait_supervised", "labelling": "z", "labelling_mode": "session", "level": "session",
            "classes": {"a": ["a"], "b": ["b"]}, "positive_class": "b", "split": "mine_v1",
            "unit": {"epoch_length_s": 60, "length": 1, "step_size": 1, "max_gap_days": 0}}
    design = study_design.Design(analysis="classification", question="prediction", task=task, target_kind="classes",
                                 task_kind="binary", labelled=True, n_classes=2, protocol="single_split",
                                 how_used="hold_out")
    app = AppTest.from_function(_launch_step, default_timeout=60)
    app.session_state["toy.root"] = str(tmp_path)
    app.session_state["toy.design"] = design
    app.session_state["toy.waiting"] = ["the score (③)", "the cut-off (③)"]
    app.run()
    said = j.texts(j.ok(app))
    assert "the score (③)" in said and "the cut-off (③)" in said


# --- keys and icons ---------------------------------------------------------------------------------------------


def test_the_keys_are_the_specifications():
    assert steps_ui.step_key("riseup.models", "/r") == "riseup.models::step./r"
    assert steps_ui.button_key("riseup.models", "/r", 3) == "riseup.models.do.step.3./r"
    assert steps_ui.bar_container_key("riseup.models") == "riseup-models-steps"
    assert steps_ui.scroll_key("riseup.models", "/r") == "riseup.models::step.scroll./r"
    assert steps_ui.body_container_key("riseup.models", 3) == "riseup-models-steps-body-3"


def test_the_step_box_is_a_new_box_for_each_step_and_never_taken_for_the_bar():
    """The stylesheet's arrival fade plays when an element is new, so each step has its own key; and the bar's rules
    find the bar by a class ending ``-steps`` (or ``-steps`` then another class), which the box's class never does."""
    keys = {steps_ui.body_container_key(PREFIX, n) for n in range(1, 8)}
    assert len(keys) == 7
    for key in keys:
        classes = f"st-key-{key} stVerticalBlock"
        assert not classes.endswith("-steps") and "-steps " not in classes


def test_every_icon_the_bar_draws_is_one_streamlit_knows():
    names = [icon.removeprefix(":material/").removesuffix(":") for icon in steps_view.ICONS.values()]
    assert set(names) <= ALL_MATERIAL_ICONS
    assert {"arrow_back", "arrow_forward"} <= ALL_MATERIAL_ICONS
