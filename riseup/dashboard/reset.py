"""A tab's Reset: every choice on it cleared after a small confirmation, so the tab starts afresh.

Every tab keeps its choices in the session under keys of its own prefix (``riseup.preprocess``, ``riseup.design``,
…), ``pane.keep``'s registry and store (``<prefix>::choices``, ``<prefix>::kept``) and a stepper's current step
among them. A reset deletes every key of the prefixes it is given (:func:`owned`), in the confirm button's callback,
so Streamlit lets it remove a widget's key and the tab is drawn again with its defaults, on its first step.

**What it never touches.** The open dataset and the tab on screen (:data:`NEVER`), whatever prefix a caller names; a
running job, which is recorded on disk (``jobs``), not in the session; and anything on disk. The words are
``riseup.viz.views.reset``'s.
"""

from __future__ import annotations

import typing as t

import streamlit as st

from riseup.dashboard import navigation
from riseup.dashboard import state
from riseup.viz.views import reset as words

#: The session keys a reset never clears: the open dataset, its filesystem, and the tab on screen.
NEVER: frozenset[str] = frozenset({state.ROOT_KEY, state.FILESYSTEM_KEY, navigation.TAB_KEY})


def owned(key: t.Any, prefixes: t.Iterable[str]) -> bool:
    """Whether the session key ``key`` is one of the choices of a tab of ``prefixes``: the prefix itself, or a key
    under it (``<prefix>.…`` or ``<prefix>::…``), and never one of :data:`NEVER`. ``riseup.design`` does not reach
    ``riseup.dataset…`` or ``riseup.data_root``."""
    if not isinstance(key, str) or key in NEVER:
        return False
    return any(key == prefix or key.startswith((f"{prefix}.", f"{prefix}::")) for prefix in prefixes)


def clear(prefixes: t.Sequence[str]) -> None:
    """Delete every session key of ``prefixes`` (:func:`owned`). A button's callback: it runs before the tab is drawn
    again."""
    for key in [k for k in list(st.session_state.keys()) if owned(k, prefixes)]:
        del st.session_state[key]


def header(title: str, *, prefixes: t.Sequence[str], key: str, also: str | None = None) -> None:
    """The tab's heading, with its Reset beside it: a small button opening the confirmation (``also``, a line more
    where the reset clears another tab too) and the button that clears ``prefixes``."""
    left, right = st.columns([5, 1], vertical_alignment="bottom")
    left.header(title)
    with right, st.popover(words.LABEL, help=words.HELP, width="stretch"):
        st.markdown(words.CONFIRM)
        if also:
            st.caption(also)
        st.button(words.CONFIRM_BUTTON, type="primary", key=f"riseup.reset.{key}", on_click=clear,
                  args=(tuple(prefixes),))


__all__ = ["NEVER", "clear", "header", "owned"]
