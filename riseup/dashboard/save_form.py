"""The one "save this figure" form, shared by every tab that draws.

Layout only. Where a figure goes, what its name may be, what its sidecar holds
and when a save is refused are all :mod:`riseup.viz.figures`; this module asks
for a name, formats and the *Replace* choice, and says what happened.

Saving writes into the dataset root and nowhere else. There is deliberately
no download button: on a governed platform a download is a copy leaving the
environment, and taking a file out is the researcher's own act, not the app's.
"""

from __future__ import annotations

import typing as t

import streamlit as st

from riseup.dashboard import state
from riseup.viz import figures

if t.TYPE_CHECKING:
    from matplotlib.figure import Figure


def render(
    fig: Figure | t.Callable[[], Figure],
    *,
    key: str,
    tab: str,
    suggested_name: str,
    provenance: t.Callable[[], dict],
    participant_id: str | None = None,
    run_id: str | None = None,
) -> None:
    """Draw the form under a figure, and save on submit.

    Parameters
    ----------
    fig : matplotlib.figure.Figure or callable
        The figure on screen -- what is saved is exactly what is shown -- or a
        function drawing it, called only on submit: a page that shows a figure's
        cached image (``cache.actigram_png``) then draws the figure only to save
        it, from the same view model the image was drawn from.
    key : str
        A unique form key for this figure.
    tab : str
        One of ``figures.TABS``.
    suggested_name : str
        Pre-filled, already valid (``figures.suggest_name``); the user may change it.
    provenance : callable
        Returns the sidecar's parameters. Called only on submit, because
        fingerprinting the source reads it.
    participant_id : str, optional
        Required for a recording figure.
    run_id : str, optional
        Required for an explanation's figure (``tab`` ``figures.TAB_EXPLAIN``):
        it is saved beside the explanation's own, under its run.
    """
    directory = f"{figures.FIGURES_DIRNAME}/{tab}/" + (f"{participant_id}/" if participant_id else "") + (
        f"{run_id}/" if run_id else "")
    with st.form(key=key, border=True):
        st.markdown(f"**Save this figure** into `{directory}` in the dataset folder")
        name = st.text_input(
            "Name",
            value=suggested_name,
            help="Letters, digits, '.', '_' and '-' only; no extension.",
        )
        chosen = st.pills(
            "Formats",
            [f.upper() for f in figures.FORMATS],
            selection_mode="multi",
            default=["PNG"],
        )
        replace = st.checkbox(
            "Replace it if a figure with this name already exists",
            help="Saving this figure again in another format adds that format, without replacing anything.",
        )
        submitted = st.form_submit_button(f"Save to {directory}", icon=":material/save:")
    if not submitted:
        return

    name = name.strip()
    try:
        written = figures.save_figure(
            fig() if callable(fig) else fig,
            state.root(),
            tab=tab,
            name=name,
            provenance=provenance(),
            formats=[f.lower() for f in (chosen or [])],
            participant_id=participant_id,
            run_id=run_id,
            overwrite=replace,
            filesystem=state.filesystem(),
        )
    except figures.FigureExistsError as exc:
        if exc.different:
            st.warning(
                "A different figure is already saved under that name. Choose another name, or "
                "tick *Replace it*: its files are then replaced by this figure's."
            )
        else:
            st.warning(
                "This figure is already saved under that name as "
                + ", ".join(f.rsplit(".", 1)[-1].upper() for f in exc.existing)
                + ". Choose only formats not yet saved, or tick *Replace it*."
            )
        return
    except ValueError as exc:
        st.error(str(exc))
        return
    except OSError as exc:
        st.error(f"This folder can't be written to, so nothing was saved. ({exc})")
        return

    saved = [f"`{directory}{name}.{fmt}`" for fmt in written if fmt != "json"]
    st.success("Saved " + ", ".join(saved) + ", with a record of how it was made.")
