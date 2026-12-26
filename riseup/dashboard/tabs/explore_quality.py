"""Explore ▸ Recording ▸ Quality checks: the participant's own quality record.

**It renders; it decides nothing.** What each recorded key means, how a value
is written, which values are verdicts and what goes in the headline are
:mod:`riseup.viz.views.qc_record`. The whole file is always one expander away.
"""

from __future__ import annotations

import streamlit as st

from riseup.dashboard import cache
from riseup.dashboard import state
from riseup.viz import figures
from riseup.viz.views import qc_record as qc_record_view
from riseup.viz.views import recording as recording_view

_MARK = {qc_record_view.GOOD: "✓ ", qc_record_view.BAD: "⚠ "}


def _rows_frame(rows) -> list[dict]:
    return [{"Check": r.label, "Value": _MARK.get(r.verdict, "") + r.value} for r in rows]


def render(rec: recording_view.Recording, *, session: str | None = None) -> None:
    """Draw the Quality checks sub-tab for one recording: always the whole recording."""
    root = str(state.root())
    found = cache.read_qc_record(root, rec.participant_id, state.filesystem())
    st.caption(
        "How this recording was processed and checked. These facts describe the whole "
        "recording, so they are kept beside the tables rather than on any row."
        + (f" This record covers all {len(recording_view.named_sessions(rec))} sessions; "
           "the tables of sessions give each its own row." if session else "")
    )
    if found.record is None:
        where = (f" (`{figures.relative_to_root(state.root(), found.path)}`)"
                 if found.path is not None else "")
        if found.problem == qc_record_view.MISSING:
            st.info(qc_record_view.missing_words(rec.participant_id, where, found.last_build, found.n_records))
        else:
            st.warning(f"The quality record for {rec.participant_id}{where} could not be "
                       f"shown: {found.problem}.")
        return

    report = qc_record_view.qc_report(found.record, rec)
    if report.headline:
        st.markdown("**At a glance**")
        st.dataframe(_rows_frame(report.headline), hide_index=True, width="stretch")
    for section in report.sections:
        with st.expander(section.title):
            if section.rows:
                st.dataframe(_rows_frame(section.rows), hide_index=True, width="stretch")
            if section.table is not None and len(section.table):
                st.dataframe(section.table, hide_index=True, width="stretch")
            if section.note:  # under what it explains, before the settings
                st.caption(section.note)
            if section.settings:
                st.markdown(f"**{qc_record_view.SETTINGS_NOTE}**")
                st.dataframe(_rows_frame(section.settings), hide_index=True, width="stretch")
    with st.expander("Everything in the record", icon=":material/data_object:"):
        st.caption(f"`{figures.relative_to_root(state.root(), found.path)}`")
        st.json(report.record, expanded=False)
