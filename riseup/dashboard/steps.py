"""A tab's step bar, drawn: one button per step above the step on screen, and *Back* and *Next* under it.

**It draws; it decides nothing.** Which step opens, which may be opened and every word are
:mod:`riseup.viz.views.steps`'; this module draws them and moves the open step when a button is clicked.

**The open step is a value no widget owns** (:func:`step_key`, ``<prefix>::step.<root>``). The tab reads it, asks
``viz.views.steps.current`` which step to show, and stores the answer back on every run, so the step stays where
the reader put it (sticky) until a button here moves it. Every button moves it from a callback, which runs at the
start of the next run, before the tab reads the stored step, as :func:`riseup.dashboard.navigation.go_to` moves the
tab strip. A message on a step that sends the reader to another step ("Go to ④") draws its own button with
:func:`go` as its callback.

**A button under the bar brings the reader back up to it.** *Back*, *Next* and a "go to" button sit below the
bar, often at the foot of a long step, and the browser stays scrolled where the click was. So :func:`go`, their
callback, also leaves a mark for one run (:func:`scroll_key`), and :func:`bar` takes the mark away and draws, on
that run only, a few lines of inline script that scroll the bar into view (``st.html`` with
``unsafe_allow_javascript=True``: the script is in the page, nothing is fetched). The bar's own buttons leave no
mark: the reader is already there. **Nothing depends on the script**: where it does not run, the page stays where
it was.

**The bar's buttons** are keyed ``<prefix>.do.step.<n>.<root>`` (:func:`button_key`; the end view's ``n`` is one
past the last step), *Back* and *Next* :func:`back_key` and :func:`next_key`. A button key is never a choice
(``pane.choice``): Streamlit refuses to set a button's value, and a click is not a choice to carry.

**Never inside a fragment.** A fragment reruns alone, so the step drawn under the bar would not change.
"""

from __future__ import annotations

import typing as t

import streamlit as st

from riseup.viz.views import steps as steps_view

__all__ = ["back_key", "bar", "bar_container_key", "body_container_key", "button_key", "footer", "go", "next_key",
           "scroll_key", "step_key"]

#: How far under the top of the window the bar stops when a button under it brings the reader back: room for
#: Streamlit's own header, which lies over the page's first lines.
_SCROLL_MARGIN: str = "6rem"

#: The script drawn on the run after *Back*, *Next* or a "go to" button moved the step: it finds the bar by the class
#: Streamlit gives a keyed container (:func:`bar_container_key`) and scrolls it into view. It fetches nothing, and a
#: failure leaves the page where it was. The step's number makes the text differ from one move to the next: the
#: browser runs the script again only where the element's text changed. It holds no ``<`` before a letter, which
#: Streamlit's sanitiser would take for markup and drop the script for.
_SCROLL_SCRIPT: str = (
    '<script>try{{var bar=document.querySelector(".st-key-{key}");'
    'if(bar){{bar.style.scrollMarginTop="{margin}";bar.scrollIntoView({{block:"start"}});}}}}catch(error){{}}'
    "/* step {number} */</script>"
)


def step_key(prefix: str, root: str) -> str:
    """The session key holding the step open on the tab of ``prefix`` for the dataset ``root``: a value no widget
    owns, so Streamlit never drops it while another tab is open."""
    return f"{prefix}::step.{root}"


def button_key(prefix: str, root: str, number: int) -> str:
    """The key of the bar's button opening step ``number`` (the end view: one past the last step)."""
    return f"{prefix}.do.step.{number}.{root}"


def back_key(prefix: str, root: str) -> str:
    """The key of *Back* under the step."""
    return f"{prefix}.do.step.back.{root}"


def next_key(prefix: str, root: str) -> str:
    """The key of *Next* under the step."""
    return f"{prefix}.do.step.next.{root}"


def bar_container_key(prefix: str) -> str:
    """The key of the bar's container: the prefix with its dots as dashes, then ``-steps``
    (``riseup.models`` → ``riseup-models-steps``). Streamlit gives the container the class ``st-key-<key>``, which the
    stylesheet may decorate and nothing else may rely on."""
    return f"{prefix.replace('.', '-')}-steps"


def body_container_key(prefix: str, number: int) -> str:
    """The key of the container holding step ``number`` on screen (the end view: one past the last step):
    :func:`bar_container_key`, then ``-body-<n>`` (``riseup-models-steps-body-3``). The number makes it a new container
    when the step changes, so the stylesheet's arrival fade plays for the new step as it does for a new tab; the
    stylesheet may decorate its class and nothing else may rely on it."""
    return f"{bar_container_key(prefix)}-body-{number}"


def scroll_key(prefix: str, root: str) -> str:
    """The session key of the mark :func:`go` leaves for one run: the step was moved by a button under the bar, so
    :func:`bar` scrolls the bar into view, and takes the mark away."""
    return f"{prefix}::step.scroll.{root}"


def _open(prefix: str, root: str, number: int) -> None:
    """Open step ``number``: the callback of the bar's own buttons, which leaves no mark to scroll by."""
    st.session_state[step_key(prefix, root)] = number


def go(prefix: str, root: str, number: int) -> None:
    """Open step ``number`` (or the end view) of the tab of ``prefix``: a button's callback, run before the tab reads
    the stored step on the next run. A step that may not open then gives way (``viz.views.steps.current``).

    The callback of *Back*, *Next* and every "go to" button, which sit under the bar: where it moves the step it
    also leaves the mark (:func:`scroll_key`) by which :func:`bar` brings the reader back up to the bar, once."""
    key = step_key(prefix, root)
    if st.session_state.get(key) != number:
        st.session_state[scroll_key(prefix, root)] = True
    st.session_state[key] = number


def bar(steps: t.Sequence[steps_view.Step], *, prefix: str, root: str, current: int,
        end: steps_view.Step | None = None) -> None:
    """Draw the step bar: a button per step (and one for the end view where ``end`` is given), each with two centred
    lines under it (``viz.views.steps.status_lines``: its state as an icon and a word, then its answer where it has
    one), then the legend and how far the reader has come. A step answered after one that is still to choose is
    shown on hold, and counted so (``viz.views.steps.on_hold``). On the run after :func:`go` moved the step, it also
    scrolls the bar into view (the module's note).

    Parameters
    ----------
    steps : sequence of viz.views.steps.Step
        The tab's steps, numbered 1, 2, ... in order.
    prefix : str
        The tab's prefix (``riseup.models``), naming the keys.
    root : str
        The dataset, naming the keys: each dataset keeps its own open step.
    current : int
        The step on screen, as ``viz.views.steps.current`` returned it: its button is the primary one.
    end : viz.views.steps.Step, optional
        The tab's end view, numbered ``len(steps) + 1``, with its own state and reason.

    Raises
    ------
    ValueError
        An end view not numbered one past the last step.

    Notes
    -----
    A button is disabled where its step is not reachable (a step before it is still to choose) or not needed; its
    tooltip is the step's reason. The lines are centred by ``st.caption``'s own ``text_alignment``, never by the
    stylesheet. At phone width the columns stack, as Streamlit's do. The script's element has no height and sits in
    a container with no gap, under the legend, so the page is laid out the same with it and without it.
    """
    if end is not None and end.number != len(steps) + 1:
        raise ValueError(f"the end view is numbered {len(steps) + 1}, one past the last step, not {end.number}")
    shown = steps_view.on_hold(steps)  # a step answered after one still to choose is on hold, never Done
    cells = [*shown, *([end] if end is not None else [])]
    scroll = bool(st.session_state.pop(scroll_key(prefix, root), False))  # one run only, drawn or not
    with st.container(key=bar_container_key(prefix)):
        for column, step in zip(st.columns(len(cells)), cells):
            here = step.number == current
            label = (steps_view.end_label(step, current=here) if step is end
                     else steps_view.bar_label(step, current=here))
            with column:
                st.button(label, key=button_key(prefix, root, step.number), help=step.reason,
                          type="primary" if here else "tertiary",
                          disabled=not steps_view.reachable(steps, step.number) or step.state == steps_view.NOT_NEEDED,
                          on_click=_open, args=(prefix, root, step.number))
                for line in steps_view.status_lines(step):
                    if line:
                        st.caption(line, text_alignment="center")
        with st.container(gap=None):
            st.caption(f"{steps_view.progress_words(shown)}. {steps_view.LEGEND}")
            if scroll:
                st.html(_SCROLL_SCRIPT.format(key=bar_container_key(prefix), margin=_SCROLL_MARGIN, number=current),
                        unsafe_allow_javascript=True)


def footer(steps: t.Sequence[steps_view.Step], *, prefix: str, root: str, current: int, has_end: bool,
           end_title: str | None = None) -> None:
    """Draw *Back* and *Next* under the step on screen, each naming the step it opens; *Next* is disabled until the
    step on screen is settled, its tooltip then saying what is still to choose.

    Parameters
    ----------
    steps : sequence of viz.views.steps.Step
        The tab's steps, numbered 1, 2, ... in order.
    prefix, root : str
        As :func:`bar`'s.
    current : int
        The step on screen (``len(steps) + 1``: the end view, which has *Back* only).
    has_end : bool
        Whether the tab ends on an end view: *Next* on the last step then opens it.
    end_title : str, optional
        The end view's title, which *Next* names on the last step (Study design's *Your study*); without it, *Next*
        says ``viz.views.steps.END_TITLE``.

    Raises
    ------
    ValueError
        An ``end_title`` given to a tab with no end view.
    """
    if end_title is not None and not has_end:
        raise ValueError("an end view's title is given, and the tab has no end view (has_end=False)")
    back = steps_view.previous_number(steps, current)
    ahead = steps_view.next_number(steps, current, has_end=has_end)
    on_screen = steps[current - 1] if current <= len(steps) else None
    with st.container(key=f"{bar_container_key(prefix)}-footer"):
        left, right = st.columns(2)
        if back is not None:
            with left:
                st.button(steps_view.back_label(steps[back - 1].title), key=back_key(prefix, root),
                          icon=":material/arrow_back:", on_click=go, args=(prefix, root, back))
        if ahead is not None:
            title = steps[ahead - 1].title if ahead <= len(steps) else (end_title or steps_view.END_TITLE)
            settled = on_screen is not None and on_screen.settled
            with right, st.container(horizontal_alignment="right"):
                st.button(steps_view.next_label(title), key=next_key(prefix, root), type="primary",
                          icon=":material/arrow_forward:", icon_position="right", disabled=not settled,
                          help=None if settled or on_screen is None else on_screen.reason,
                          on_click=go, args=(prefix, root, ahead))
