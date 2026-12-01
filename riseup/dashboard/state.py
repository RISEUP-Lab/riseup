"""The session contract: the resolved root, and nothing else global.

One tab resolves the root; every other tab reads it. Without that the path is
typed once per tab and the tabs can disagree about which dataset they are
showing -- five chances to be looking at something other than what the header
says.

**Only the root lives here.** Everything else a tab needs is derived from it
and cached, because session state that accumulates becomes session state that
disagrees with the disk: Streamlit re-runs the script on every interaction, and
a value stashed three interactions ago is a value nobody re-checked.
"""

from __future__ import annotations

import typing as t

import streamlit as st

from riseup.preprocessing.io import paths

#: Session keys. Namespaced so a future tab cannot collide with them by accident.
ROOT_KEY: str = "riseup.data_root"
FILESYSTEM_KEY: str = "riseup.data_root_filesystem"


def set_root(root: paths.StorePath, filesystem: t.Any | None = None) -> None:
    """Record the resolved root for every other tab.

    The *resolved* root: a caller passes what ``paths.resolve`` or
    ``workbench.resolve_data_root`` returned, never the raw text a user typed.
    A bucket URI needs its filesystem to travel with it, and separating the two
    is how one comes to be used without the other.
    """
    st.session_state[ROOT_KEY] = paths.as_location(root)
    st.session_state[FILESYSTEM_KEY] = filesystem


def root() -> paths.StorePath | None:
    """The resolved root, or ``None`` when no dataset has been chosen yet."""
    return st.session_state.get(ROOT_KEY)


def filesystem() -> t.Any | None:
    """The filesystem the root is addressed through, if it needs one."""
    return st.session_state.get(FILESYSTEM_KEY)


def has_root() -> bool:
    """Whether a dataset has been resolved this session."""
    return root() is not None


def clear() -> None:
    """Forget the root. What a user pointing at a different dataset wants."""
    st.session_state.pop(ROOT_KEY, None)
    st.session_state.pop(FILESYSTEM_KEY, None)
