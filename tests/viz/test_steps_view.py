"""``riseup.viz.views.steps``: a tab's steps, which one is open, and the bar's words.

- **Which step opens** (``current``): the one asked for where every step before it is settled and it is needed; the
  first step still to choose otherwise; with none, the end view, or the last step needed.
- **Back and Next** skip the steps not needed, and Next reaches the end view only where the tab has one.
- **Every state is said in words and by an icon**; colour only decorates.
"""

from __future__ import annotations

import dataclasses

import pytest

from riseup.viz.views import steps as view
from riseup.viz.views.steps import DONE, NOT_NEEDED, OPTIONAL, TODO, Step


def _steps(*states: str) -> list[Step]:
    return [Step(number, f"Step {number}", state) for number, state in enumerate(states, start=1)]


# --- the step ---------------------------------------------------------------------------------------------------


@pytest.mark.parametrize("state, settled", [(TODO, False), (DONE, True), (OPTIONAL, True), (NOT_NEEDED, True)])
def test_a_step_is_settled_unless_something_is_still_to_choose(state, settled):
    assert Step(1, "Analysis", state).settled is settled


def test_a_step_in_an_unknown_state_or_numbered_below_one_is_refused():
    with pytest.raises(ValueError, match="not one of"):
        Step(1, "Analysis", "finished")
    with pytest.raises(ValueError, match="numbered from 1"):
        Step(0, "Analysis", TODO)


def test_steps_not_numbered_one_two_three_in_order_are_refused():
    with pytest.raises(ValueError, match="numbered 1 to 2"):
        view.current([Step(1, "a", DONE), Step(3, "b", TODO)], None, has_end=False)
    with pytest.raises(ValueError, match="at least one step"):
        view.current([], None, has_end=False)


# --- reachable --------------------------------------------------------------------------------------------------


def test_a_step_is_reachable_once_every_step_before_it_is_settled():
    steps = _steps(DONE, OPTIONAL, TODO, NOT_NEEDED)
    assert [view.reachable(steps, n) for n in (1, 2, 3, 4)] == [True, True, True, False]
    assert view.reachable(steps, 5) is False  # the end view, with a step still to choose


def test_the_end_view_is_reachable_once_every_step_is_settled():
    assert view.reachable(_steps(DONE, NOT_NEEDED, OPTIONAL), 4)


def test_a_number_outside_the_steps_and_the_end_view_is_not_reachable():
    steps = _steps(DONE, DONE)
    assert not view.reachable(steps, 0)
    assert not view.reachable(steps, 4)


# --- current ----------------------------------------------------------------------------------------------------


def test_the_first_run_opens_the_first_step_still_to_choose():
    assert view.current(_steps(DONE, TODO, TODO), None, has_end=True) == 2


def test_a_step_asked_for_stays_open_when_it_becomes_settled():
    """Sticky: the reader on ② stays there when ② is settled; only a click moves them."""
    assert view.current(_steps(DONE, TODO, TODO), 2, has_end=False) == 2
    assert view.current(_steps(DONE, DONE, TODO), 2, has_end=False) == 2


def test_a_settled_step_before_the_first_one_still_to_choose_may_be_reopened():
    assert view.current(_steps(DONE, DONE, TODO), 1, has_end=True) == 1


def test_a_step_asked_for_that_is_no_longer_reachable_gives_way_to_the_first_one_still_to_choose():
    """The reader was on ③; ① became to choose again (an answer of ① changed): ① opens."""
    assert view.current(_steps(TODO, DONE, DONE), 3, has_end=True) == 1


def test_a_step_asked_for_that_is_not_needed_gives_way():
    assert view.current(_steps(DONE, NOT_NEEDED, TODO), 2, has_end=False) == 3
    assert view.current(_steps(DONE, NOT_NEEDED, DONE), 2, has_end=True) == 4
    assert view.current(_steps(DONE, DONE, NOT_NEEDED), 3, has_end=False) == 2


def test_with_every_step_settled_the_end_view_opens_where_the_tab_has_one():
    assert view.current(_steps(DONE, NOT_NEEDED, OPTIONAL), None, has_end=True) == 4


def test_with_every_step_settled_and_no_end_view_the_last_step_needed_opens():
    assert view.current(_steps(DONE, OPTIONAL, DONE), None, has_end=False) == 3
    assert view.current(_steps(DONE, DONE, NOT_NEEDED), None, has_end=False) == 2


def test_with_every_step_not_needed_and_no_end_view_the_last_step_opens():
    assert view.current(_steps(NOT_NEEDED, NOT_NEEDED), None, has_end=False) == 2


def test_the_end_view_asked_for_opens_only_where_the_tab_has_one_and_every_step_is_settled():
    assert view.current(_steps(DONE, DONE), 3, has_end=True) == 3
    assert view.current(_steps(DONE, DONE), 3, has_end=False) == 2
    assert view.current(_steps(DONE, TODO), 3, has_end=True) == 2


def test_the_end_view_stays_open_and_a_settled_step_can_be_reopened_from_it():
    steps = _steps(DONE, NOT_NEEDED, DONE)
    assert view.current(steps, 4, has_end=True) == 4
    assert view.current(steps, 1, has_end=True) == 1


@pytest.mark.parametrize("requested", [0, -1, 9, True, "2"])
def test_a_stored_value_that_names_no_step_is_read_as_none(requested):
    assert view.current(_steps(DONE, TODO), requested, has_end=False) == 2


# --- Back and Next ----------------------------------------------------------------------------------------------


def test_next_and_back_skip_a_step_not_needed_in_the_middle():
    steps = _steps(DONE, NOT_NEEDED, TODO, TODO)
    assert view.next_number(steps, 1, has_end=False) == 3
    assert view.previous_number(steps, 3) == 1


def test_next_from_the_last_step_opens_the_end_view_only_where_the_tab_has_one():
    steps = _steps(DONE, DONE)
    assert view.next_number(steps, 2, has_end=True) == 3
    assert view.next_number(steps, 2, has_end=False) is None
    assert view.next_number(steps, 3, has_end=True) is None  # from the end view


def test_a_step_not_needed_at_the_end_is_skipped_too():
    steps = _steps(DONE, DONE, NOT_NEEDED)
    assert view.next_number(steps, 2, has_end=True) == 4
    assert view.next_number(steps, 2, has_end=False) is None
    assert view.previous_number(steps, 4) == 2  # back from the end view


def test_back_from_the_first_step_needed_is_none():
    assert view.previous_number(_steps(DONE, TODO), 1) is None
    assert view.previous_number(_steps(NOT_NEEDED, TODO), 2) is None


# --- words ------------------------------------------------------------------------------------------------------


def test_progress_counts_only_the_steps_still_to_choose_and_those_done():
    # The bar as Models showed it: ① and ② done, ③ to choose, ④ optional, ⑤ to choose.
    assert view.progress_words(_steps(DONE, DONE, TODO, OPTIONAL, TODO)) == "2 of 4 needed steps done"
    assert view.progress_words(_steps(DONE, DONE, DONE, OPTIONAL, DONE)) == "All 4 needed steps done"
    assert view.progress_words(_steps(DONE, TODO, NOT_NEEDED, OPTIONAL, TODO)) == "1 of 3 needed steps done"
    assert view.progress_words(_steps(DONE, NOT_NEEDED, DONE)) == "All 2 needed steps done"
    assert view.progress_words(_steps(TODO)) == "0 of 1 needed step done"
    assert view.progress_words(_steps(TODO, OPTIONAL)) == "0 of 1 needed step done"
    assert view.progress_words(_steps(DONE)) == "The needed step is done"
    assert view.progress_words(_steps(NOT_NEEDED)) == "No step is needed"
    assert view.progress_words(_steps(OPTIONAL, NOT_NEEDED)) == "No step is needed"


@pytest.mark.parametrize("state", view.STATES)
def test_every_state_has_words_an_icon_a_colour_and_a_place_in_the_legend(state):
    assert view.WORDS[state] and view.ICONS[state].startswith(":material/") and view.COLOURS[state]
    assert f"{view.ICONS[state]} {view.WORDS[state].lower()}" in view.LEGEND


def test_the_icons_tell_the_states_apart_without_colour():
    assert len(set(view.ICONS.values())) == len(view.STATES)
    assert len(set(view.WORDS.values())) == len(view.STATES)


def test_a_button_says_its_number_and_its_title_with_no_icon_and_the_open_one_is_bold():
    """The state's icon is under the button, never on it: beside the title it cut the title off (seven buttons
    across a laptop's page leave room for the numeral and about ten letters)."""
    step = Step(3, "Windows", DONE, answer="60 s · 7 days")
    assert view.bar_label(step, current=False) == "③ Windows"
    assert view.bar_label(step, current=True) == "**③ Windows**"
    for state in view.STATES:
        assert ":material/" not in view.bar_label(Step(6, "Recruitment", state), current=False)


@pytest.mark.parametrize("state", view.STATES)
def test_the_first_line_under_a_button_says_the_state_by_its_icon_then_its_word(state):
    first, _ = view.status_lines(Step(1, "Analysis", state))
    assert first == f":{view.COLOURS[state]}[{view.ICONS[state]} {view.WORDS[state]}]"
    own, _ = view.status_lines(Step(5, "Launch", state, words="To check"))
    assert own == f":{view.COLOURS[state]}[{view.ICONS[state]} To check]"  # its own words keep the state's icon


def test_the_end_view_is_labelled_without_a_number():
    end = Step(7, "Your study", TODO, reason="The library refuses the study.")
    assert view.end_label(end, current=False) == "Your study"
    assert view.end_label(end, current=True) == "**Your study**"


def test_a_step_past_the_numerals_is_refused_on_the_bar():
    with pytest.raises(ValueError, match="at most 8"):
        view.bar_label(Step(9, "Ninth", TODO), current=False)


def test_the_two_lines_under_a_button_are_the_state_in_words_then_the_answer():
    assert view.status_lines(Step(3, "Windows", DONE, answer="7-day windows")) == (
        ":green[:material/check_circle: Done]", "7-day windows")
    assert view.status_lines(Step(2, "Labels", DONE)) == (":green[:material/check_circle: Done]", None)
    assert view.status_lines(Step(2, "Labels", TODO, reason="the groups")) == (
        ":orange[:material/radio_button_unchecked: To choose]", None)
    assert view.status_lines(Step(4, "Controls", OPTIONAL)) == (":gray[:material/add_circle: Optional]", None)
    assert view.status_lines(Step(4, "Controls", OPTIONAL, answer="none added")) == (
        ":gray[:material/add_circle: Optional]", "none added")


def test_a_step_not_needed_says_its_answer_and_without_one_why():
    why = Step(6, "Recruitment", NOT_NEEDED, reason="No label file is read, so nobody is recruited by a label")
    assert view.status_lines(why) == (":gray[:material/do_not_disturb_on: Not needed]", why.reason)
    short = dataclasses.replace(why, answer="no labels read")
    assert view.status_lines(short) == (":gray[:material/do_not_disturb_on: Not needed]", "no labels read")


def test_a_step_may_say_its_own_words_in_place_of_its_state_s():
    assert Step(5, "Launch", TODO).words is None
    assert view.status_lines(Step(5, "Launch", TODO, words="Not yet")) == (
        ":orange[:material/radio_button_unchecked: Not yet]", None)
    assert view.status_lines(Step(5, "Launch", DONE, words="Ready")) == (":green[:material/check_circle: Ready]", None)


def test_a_bracket_in_either_line_is_escaped():
    first, second = view.status_lines(Step(1, "Analysis", DONE, answer="groups [a, b]", words="Read [x]"))
    assert first == ":green[:material/check_circle: Read \\[x\\]]" and second == "groups \\[a, b\\]"


def test_back_and_next_name_the_step_they_open():
    assert view.back_label("Labels") == "Back: Labels"
    assert view.next_label("Windows") == "Next: Windows"
    assert view.next_label(view.END_TITLE) == "Next: what you chose"


def test_what_is_still_to_choose_is_one_line():
    assert view.still_to_choose_words(["the score (③)", "the cut-off (③)."]) == \
        "Still to choose: the score (③); the cut-off (③)."


def test_a_step_answered_after_one_still_to_choose_is_on_hold_and_not_counted_done():
    """A refusal sends the reader back to ②: ③, answered, is locked, so the bar must not call it Done."""
    step = Step
    bar = [step(1, "Selection", view.DONE, answer="on one fold"),
           step(2, "Models", view.TODO, reason="`a` cannot run as it stands: its card says why."),
           step(3, "Score", view.DONE, answer="AUROC"),
           step(4, "Controls", view.OPTIONAL, answer="none added"),
           step(5, "Launch", view.TODO, words="Not yet")]
    shown = view.on_hold(bar)
    assert [s.state for s in shown] == [view.DONE, view.TODO, view.TODO, view.OPTIONAL, view.TODO]
    held = shown[2]
    assert held.words == view.ON_HOLD and held.answer == "AUROC"  # its answer is kept
    assert held.reason == "Your answer here is kept. It waits for ② Models, which is still to choose."
    assert view.status_lines(held) == (":orange[:material/radio_button_unchecked: On hold]", "AUROC")
    assert shown[0] is bar[0] and shown[1] is bar[1] and shown[3] is bar[3] and shown[4] is bar[4]
    assert view.progress_words(shown) == "1 of 4 needed steps done"
    # Which steps may open is the same either way, and with nothing to choose before it nothing is on hold.
    assert [view.reachable(shown, n) for n in range(1, 7)] == [view.reachable(bar, n) for n in range(1, 7)]
    settled = [bar[0], dataclasses.replace(bar[1], state=view.DONE), *bar[2:]]
    assert view.on_hold(settled) == settled
