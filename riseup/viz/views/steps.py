"""A tab's numbered steps, one on screen at a time: their states, which one is open, and the bar's words.

**What a step is.** A tab that asks its questions in order (Study design, Models) splits them into numbered
**steps**, each one part of the tab with its own heading. Above the step on screen, a **bar** names every step by
its number and one short word (:func:`bar_label`) and says, on two lines under it, its state (an icon and a word)
and, once chosen, its answer in a few words (:func:`status_lines`); under the step, *Back* and *Next*. A tab may
end on an **end view**
(Study design's *Your study*), shown once every step is settled and the reader goes past the last one. It is
numbered one past the last step, and is no step itself: it asks nothing.

**The four states** (:data:`STATES`). A step is **to choose** (:data:`TODO`: something is still to choose, or
something chosen is refused), **done** (:data:`DONE`, with what was chosen), **optional** (:data:`OPTIONAL`: nothing
is needed, and something may be added) or **not needed** (:data:`NOT_NEEDED`: the study asks nothing of it, and
the reason says why). A step that is not *to choose* is **settled**; a step is **reachable** once every step before
it is settled, since a later step is worked out from the earlier answers. For the same reason the bar never calls
*Done* a step answered after one that is still to choose: it shows it **on hold** (:func:`on_hold`).

**Which step is open.** :func:`current` takes the step the reader asked for and keeps it where it is still
reachable; the tab stores what it returns on every run, so the open step is *sticky*: a step becoming settled
never moves the reader, and only the bar, *Back*, *Next* or a button sending the reader to a step do. A step the
reader asked for that is no longer reachable, or no longer needed, gives way to the first step still to choose.

**Words.** Every state is said in words (:data:`WORDS`) and by an icon (:data:`ICONS`, Material Symbols), side by
side on the first line under the step's button, and :data:`LEGEND` says what each icon means; colour
(:data:`COLOURS`) only decorates, so a reader who cannot tell
green from orange loses nothing. Every function is pure: :mod:`riseup.dashboard.steps` draws the bar from them.

- :class:`Step`, :data:`STATES` and the four states; :data:`NUMBERS`, the bar's numerals;
- :func:`reachable`, :func:`current`, :func:`next_number`, :func:`previous_number`: which steps may open, and which
  one does;
- :func:`on_hold` and :data:`ON_HOLD`: a step answered that waits for a step before it, as the bar shows it;
- :func:`progress_words`, :func:`bar_label`, :func:`end_label`, :func:`status_lines`, :data:`LEGEND`,
  :func:`back_label`, :func:`next_label`, :data:`END_TITLE` and :func:`still_to_choose_words`: the bar's words.
"""

from __future__ import annotations

import dataclasses
import typing as t

__all__ = [
    "COLOURS",
    "DONE",
    "END_TITLE",
    "ICONS",
    "LEGEND",
    "NOT_NEEDED",
    "NUMBERS",
    "ON_HOLD",
    "OPTIONAL",
    "STATES",
    "Step",
    "TODO",
    "WORDS",
    "back_label",
    "bar_label",
    "current",
    "end_label",
    "next_label",
    "next_number",
    "on_hold",
    "previous_number",
    "progress_words",
    "reachable",
    "status_lines",
    "still_to_choose_words",
]

TODO, DONE, OPTIONAL, NOT_NEEDED = "todo", "done", "optional", "not_needed"

#: Every state a step may be in.
STATES: tuple[str, ...] = (TODO, DONE, OPTIONAL, NOT_NEEDED)

#: The bar's numerals, the panes' own (``① Analysis``): a tab has at most this many steps.
NUMBERS: tuple[str, ...] = ("①", "②", "③", "④", "⑤", "⑥", "⑦", "⑧")

#: Each state in words: on the first line under a step's button, after its icon, unless the step says its own
#: (``Step.words``).
WORDS: dict[str, str] = {TODO: "To choose", DONE: "Done", OPTIONAL: "Optional", NOT_NEEDED: "Not needed"}

#: Each state's icon (Material Symbols), before the state's word on the first line under the step's button
#: (:func:`status_lines`) and in :data:`LEGEND`. Never on the button: a button has room for its number and one word.
ICONS: dict[str, str] = {
    TODO: ":material/radio_button_unchecked:",
    DONE: ":material/check_circle:",
    OPTIONAL: ":material/add_circle:",
    NOT_NEEDED: ":material/do_not_disturb_on:",
}

#: Each state's colour, decoration only: the words and the icon say the state without it.
COLOURS: dict[str, str] = {TODO: "orange", DONE: "green", OPTIONAL: "gray", NOT_NEEDED: "gray"}

#: What each icon means, in words, on one line under the bar.
LEGEND: str = " · ".join(f"{ICONS[state]} {WORDS[state].lower()}" for state in STATES)

#: What *Next* names on the last step where the tab's end view has no title of its own (:func:`next_label`).
END_TITLE: str = "what you chose"


@dataclasses.dataclass(frozen=True)
class Step:
    """One numbered step of a tab, as the bar shows it.

    Attributes
    ----------
    number : int
        1-based, as the bar numbers it; a tab's steps are numbered 1, 2, ... in order, and its end view one past
        the last.
    title : str
        The bar's name for it, one short word (``"Analysis"``): a button has a fifth to a seventh of the page's
        width. The step's heading on its panel is the tab's own.
    state : str
        One of :data:`STATES`.
    answer : str or None
        The second line under the button (:func:`status_lines`): what was chosen, or what the step comes to, in two
        to four words that make sense beside the title alone, with no state's word before them and no full stop
        (``"7-day windows"``, ``"3 models"``, ``"none added"``).
    reason : str or None
        The longer words: the button's tooltip, and what the panel says is still to choose. Where :data:`TODO`: what
        is still to choose, or what is wrong; where :data:`NOT_NEEDED`: why (also the second line under the button
        where the step has no ``answer``).
    words : str or None
        Said on the first line under the button in place of the state's word (:data:`WORDS`), for a step whose state
        the usual word would misname (a step where nothing is chosen is never "to choose").

    Raises
    ------
    ValueError
        A state not in :data:`STATES`, or a number below 1.
    """

    number: int
    title: str
    state: str
    answer: str | None = None
    reason: str | None = None
    words: str | None = None

    def __post_init__(self) -> None:
        if self.state not in STATES:
            raise ValueError(f"step {self.number} ({self.title!r}) has state {self.state!r}, not one of {STATES}")
        if not isinstance(self.number, int) or isinstance(self.number, bool) or self.number < 1:
            raise ValueError(f"step {self.title!r} is numbered {self.number!r}: steps are numbered from 1")

    @property
    def settled(self) -> bool:
        """Whether nothing is still to choose here: the step is done, optional or not needed."""
        return self.state != TODO


def _checked(steps: t.Sequence[Step]) -> t.Sequence[Step]:
    """``steps``, refused unless they are numbered 1, 2, ... in order: every function here reads step ``n`` as
    ``steps[n - 1]``."""
    if not steps:
        raise ValueError("a tab with a step bar has at least one step")
    numbers = [step.number for step in steps]
    if numbers != list(range(1, len(steps) + 1)):
        raise ValueError(f"steps are numbered 1 to {len(steps)} in order, not {numbers}")
    return steps


def reachable(steps: t.Sequence[Step], number: int) -> bool:
    """Whether step ``number`` may be opened: every step numbered below it is settled.

    The end view (``len(steps) + 1``) is reachable once every step is settled. A number outside ``1`` to
    ``len(steps) + 1`` is not reachable. Whether a reachable step is needed is its own state's to say
    (:data:`NOT_NEEDED`), not this function's.

    Parameters
    ----------
    steps : sequence of Step
        The tab's steps, numbered 1, 2, ... in order.
    number : int
        A step's number, or ``len(steps) + 1`` for the end view.

    Returns
    -------
    bool
    """
    _checked(steps)
    if not 1 <= number <= len(steps) + 1:
        return False
    return all(step.settled for step in steps[:number - 1])


def _openable(steps: t.Sequence[Step], number: int, *, has_end: bool) -> bool:
    if number == len(steps) + 1:
        return has_end and reachable(steps, number)
    return reachable(steps, number) and steps[number - 1].state != NOT_NEEDED


def current(steps: t.Sequence[Step], requested: int | None, *, has_end: bool) -> int:
    """The step to show: the one asked for where it may open, otherwise the first one still to choose.

    The tab stores what this returns on every run (:mod:`riseup.dashboard.steps`), so the step shown is sticky: a
    step becoming settled moves no one, and only the reader's own click does.

    Parameters
    ----------
    steps : sequence of Step
        The tab's steps, numbered 1, 2, ... in order.
    requested : int or None
        The step stored on the last run, or set by a click; ``None`` on the tab's first run.
    has_end : bool
        Whether the tab ends on an end view, numbered ``len(steps) + 1``.

    Returns
    -------
    int
        ``requested`` where it is reachable and not :data:`NOT_NEEDED` (the end view: only with ``has_end``);
        otherwise the first step still to choose; with none, the end view (``has_end``) or the last step that is
        not :data:`NOT_NEEDED` (the last step, where every step is not needed).
    """
    _checked(steps)
    if isinstance(requested, int) and not isinstance(requested, bool) and 1 <= requested <= len(steps) + 1:
        if _openable(steps, requested, has_end=has_end):
            return requested
    for step in steps:
        if step.state == TODO:
            return step.number
    if has_end:
        return len(steps) + 1
    needed = [step.number for step in steps if step.state != NOT_NEEDED]
    return needed[-1] if needed else len(steps)


def next_number(steps: t.Sequence[Step], number: int, *, has_end: bool) -> int | None:
    """The step *Next* opens from step ``number``: the next one that is not :data:`NOT_NEEDED`; after the last, the
    end view (``len(steps) + 1``, only with ``has_end``); from the end view, or after the last step of a tab with
    none, ``None``.

    Whether the current step is settled, which *Next* waits for, is the caller's to check.
    """
    _checked(steps)
    for step in steps[number:]:
        if step.state != NOT_NEEDED:
            return step.number
    if has_end and number <= len(steps):
        return len(steps) + 1
    return None


def previous_number(steps: t.Sequence[Step], number: int) -> int | None:
    """The step *Back* opens from step ``number`` (or from the end view, ``len(steps) + 1``): the previous one that
    is not :data:`NOT_NEEDED`; ``None`` from the first."""
    _checked(steps)
    for step in reversed(steps[:max(number - 1, 0)]):
        if step.state != NOT_NEEDED:
            return step.number
    return None


#: Said under a step that was answered and now waits for a step before it (:func:`on_hold`).
ON_HOLD: str = "On hold"


def on_hold(steps: t.Sequence[Step]) -> list[Step]:
    """The steps as the bar shows them: a step that is done while a step before it is still to choose is **on
    hold**, never *Done*.

    A later step is worked out from the earlier answers, so its answer stands only once they do: where a refusal,
    or a changed choice, sends the reader back to an earlier step, the bar would otherwise lock a later step
    (:func:`reachable`) and still call it *Done*. Such a step is shown still to choose (:data:`TODO`), saying
    :data:`ON_HOLD` in place of the state's word; its answer is kept on the second line, and its reason names the
    step it waits for. The counter (:func:`progress_words`) reads these steps too, so it never counts as done a
    step the bar does not call done. An optional step and one not needed are left as they are: nothing was
    answered there. Which steps may open is unchanged (a step on hold was not reachable already), so the tab keeps
    navigating by its own steps.
    """
    _checked(steps)
    out: list[Step] = []
    waits_for: Step | None = None
    for step in steps:
        if waits_for is not None and step.state == DONE:
            step = dataclasses.replace(
                step, state=TODO, words=ON_HOLD,
                reason=f"Your answer here is kept. It waits for {_number(waits_for)} {waits_for.title}, which is "
                       "still to choose.")
        elif waits_for is None and step.state == TODO:
            waits_for = step
        out.append(step)
    return out


def progress_words(steps: t.Sequence[Step]) -> str:
    """How far the reader has come, in words: ``"2 of 4 needed steps done"``.

    Only the steps that need something are counted: those still to choose and those done. An optional step and one
    not needed are in neither number, since nothing is needed there.
    """
    _checked(steps)
    needed = [step for step in steps if step.state in (TODO, DONE)]
    if not needed:
        return "No step is needed"
    done = sum(step.state == DONE for step in needed)
    noun = "step" if len(needed) == 1 else "steps"
    if done == len(needed):
        return f"All {len(needed)} needed {noun} done" if len(needed) > 1 else "The needed step is done"
    return f"{done} of {len(needed)} needed {noun} done"


def _number(step: Step) -> str:
    if step.number > len(NUMBERS):
        raise ValueError(f"step {step.number} ({step.title!r}): the bar numbers at most {len(NUMBERS)} steps")
    return NUMBERS[step.number - 1]


def bar_label(step: Step, *, current: bool) -> str:
    """The step's button on the bar, as markdown: its number and its title (``"③ Windows"``), in bold where it is the
    step on screen (a mark that is no colour). The state is said under the button (:func:`status_lines`), never on
    it: with seven buttons across the page, a state's icon beside the title cut the title off."""
    words = f"{_number(step)} {step.title}"
    return f"**{words}**" if current else words


def end_label(step: Step, *, current: bool) -> str:
    """The end view's button on the bar, as markdown: its title alone, with no number, since the end view is no step
    (``"Your study"``); in bold where it is on screen. Its state is said under it, as a step's is."""
    return f"**{step.title}**" if current else step.title


def _escaped(text: str) -> str:
    """``text`` with its square brackets escaped: a bracket would end a coloured span (``:green[...]``), and a pair
    of them could read as a link or a colour of its own."""
    return text.replace("[", "\\[").replace("]", "\\]")


def status_lines(step: Step) -> tuple[str, str | None]:
    """The two lines under a step's button, as markdown.

    The first is the step's state, said twice: its icon (:data:`ICONS`), then its word (:data:`WORDS`), or the
    step's own ``words`` where it sets them; both coloured, as decoration only. The second is its ``answer`` where it
    has one; for a step not needed with no answer, its
    ``reason`` (it cannot be opened to say why); otherwise ``None``, and nothing is drawn. A step still to choose
    keeps its reason for its button's tooltip, where it may be long.

    ``(":green[:material/check_circle: Done]", "7-day windows")``,
    ``(":orange[:material/radio_button_unchecked: To choose]", None)``,
    ``(":gray[:material/do_not_disturb_on: Not needed]", "no labels read")``.
    """
    first = f":{COLOURS[step.state]}[{ICONS[step.state]} {_escaped(step.words or WORDS[step.state])}]"
    second = step.answer or (step.reason if step.state == NOT_NEEDED else None)
    return first, _escaped(second) if second else None


def back_label(title: str) -> str:
    """*Back*'s words, naming the step it opens: ``"Back: Labels"``."""
    return f"Back: {title}"


def next_label(title: str) -> str:
    """*Next*'s words, naming the step (or end view) it opens: ``"Next: Windows"``."""
    return f"Next: {title}"


def still_to_choose_words(waiting: t.Sequence[str]) -> str:
    """What the steps before still need, on one line: ``"Still to choose: the score (③); the cut-off (③)."``"""
    return "Still to choose: " + "; ".join(item.rstrip(".") for item in waiting) + "."
