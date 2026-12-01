"""The top-level tab strip: its key, its titles, and the button that opens another tab.

Apart from :mod:`riseup.dashboard.app` so a tab can import it: ``app.py`` imports every tab.

A page that sends the reader to another tab as the next step draws :func:`go_to` beside the sentence saying so, so
the reader need not scroll back up to the strip. A link inside the sentence would reload the page and lose the
session, and the study with it; a button keeps the session, as a click on the strip does.

**Why a callback.** The strip is a widget, so its value cannot be set once it is drawn, and every tab is drawn inside
it. A button's callback runs at the start of the next run, before the strip exists; the strip is then drawn with that
tab open, and the browser follows.

**Never inside a fragment.** A fragment reruns alone, so the strip would not be redrawn and the tab would not change.
"""

from __future__ import annotations

import streamlit as st

#: The session key of the tab strip: its value is the open tab's title.
TAB_KEY: str = "riseup.tab"

#: Every tab's title, in the order the work runs.
TAB_TITLES: tuple[str, ...] = ("Home", "Dataset", "Preprocess", "Explore", "Study design", "Models", "Results",
                               "Contact")


def button_key(title: str, where: str) -> str:
    """The widget key of the button opening ``title`` from the place on the page called ``where``."""
    return f"{TAB_KEY}.go.{where}.{title}"


def _open(title: str) -> None:
    st.session_state[TAB_KEY] = title


def go_to(title: str, *, where: str) -> None:
    """Draw a small button that opens the tab ``title``.

    Parameters
    ----------
    title : str
        One of :data:`TAB_TITLES`; anything else raises, since the strip would quietly open its first tab.
    where : str
        Names the place on the page, so two buttons to one tab on one page have different keys.
    """
    if title not in TAB_TITLES:
        raise ValueError(f"{title!r} is not one of the tabs {TAB_TITLES}.")
    st.button(f"Go to {title}", key=button_key(title, where), on_click=_open, args=(title,),
              icon=":material/arrow_forward:")


__all__ = ["TAB_KEY", "TAB_TITLES", "button_key", "go_to"]
