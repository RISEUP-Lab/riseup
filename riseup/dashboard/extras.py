"""Says what to install where a part of a page needs the ``models`` extra.

``riseup[dashboard]`` alone processes recordings, reads tables and shows what an experiment found; designing a study,
or reading a recorded model back in detail, needs the modelling library. Where that library is not installed, the
part of the page that needs it says so, and how to add it, in place of a traceback; the rest of the page is drawn as
usual.
"""

from __future__ import annotations

import contextlib
import typing as t

import streamlit as st

from riseup.viz.views import machine as machine_view


def words(error: ModuleNotFoundError, what: str = machine_view.DESIGNING) -> str:
    """What to install where ``error`` is a package of the ``models`` extra missing
    (``viz.views.machine.models_extra_words``); any other missing module is raised again as it is.

    Parameters
    ----------
    error : ModuleNotFoundError
        As Python raised it.
    what : str
        What needs the extra, the sentence's subject: ``"Reading each model in detail"``.

    Returns
    -------
    str
    """
    said = machine_view.models_extra_words(error, what)
    if said is None:
        raise error
    return said


@contextlib.contextmanager
def needs_models(what: str) -> t.Iterator[None]:
    """Draw a part of a page that may need the ``models`` extra: where a package of it is missing, the part ends there
    with a warning saying what to install (:func:`words`), and the page goes on after the ``with`` block. Any other
    error is raised as it is.

    Parameters
    ----------
    what : str
        What needs the extra, the sentence's subject.
    """
    try:
        yield
    except ModuleNotFoundError as error:
        st.warning(words(error, what), icon=":material/warning:")


__all__ = ["needs_models", "words"]
