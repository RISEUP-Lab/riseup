"""A refusal drawn in plain words: where, what happened and what to try, then the library's own words, folded.

**It draws; it decides nothing.** Which part a refusal is about and how it is said are
:func:`riseup.viz.views.refusals.plain`'s, pure and tested; this module puts its answer on the page: an error box
(or a warning) holding :func:`riseup.viz.views.refusals.message`, and under it an expander,
:data:`riseup.viz.views.refusals.DETAILS_LABEL`, holding the original text verbatim, to copy into a bug report.
Nothing is ever cut from those details.
"""

from __future__ import annotations

import streamlit as st

from riseup.viz.views import refusals

__all__ = ["show"]


def show(text: str, *, model: str | None = None, warning: bool = False) -> None:
    """Draw a refusal: where, what happened and what to try, then the original text in an expander.

    Parameters
    ----------
    text : str
        The refusal as received: a ``SpecsRefused`` message, a settings refusal, or a runner's output.
    model : str, optional
        The model the caller knows it is about (a card's): ``refusals.plain`` names it where the refusal is about a
        model.
    warning : bool
        Draw a warning rather than an error.
    """
    said = refusals.plain(text, model=model)
    if warning:
        st.warning(refusals.message(said), icon=":material/warning:")
    else:
        st.error(refusals.message(said), icon=":material/error:")
    with st.expander(refusals.DETAILS_LABEL):
        st.code(said.details, language="text", wrap_lines=True)
