"""Explore ▸ Recording ▸ Raw signal: the device's own files under the canonical tables.

**It renders; it decides nothing.** Which pathway reads this root, what a
session is, what a read costs, what a window holds and what preprocessing
stored for the same hours are :mod:`riseup.viz.views.raw` (and, for the
pathway itself, :mod:`riseup.viz.views.preprocess`, so the suggestion here and
the one on the Preprocess tab cannot disagree).

**One recording in memory at a time.** A pathway that can read a window reads
one; a pathway that cannot (Axivity) reads the session once, behind a button
that states the cost, and ``cache.raw_session_frames`` holds exactly one.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from riseup.dashboard import cache
from riseup.dashboard import save_form
from riseup.dashboard import state
from riseup.viz import figures
from riseup.viz.render import mpl
from riseup.viz.views import preprocess as preprocess_view
from riseup.viz.views import raw as raw_view
from riseup.viz.views import recording as recording_view

_KEY = "riseup.explore.raw"

def _k(name: str, *parts: str) -> str:
    return ".".join([_KEY, name, *[p for p in parts if p]])


def pathway_of(root: str, filesystem) -> str | None:
    """Which pathway's reader this root matches, or ``None`` when none does.

    The Preprocess tab's own suggestion, so a root the app offers to build
    with one pathway is read with the same one.
    """
    if preprocess_view.is_remote(root):
        return None
    offered = [k for k in preprocess_view.offered_pathways(root)
               if k in raw_view.RAW_PATHWAYS or k == "aou"]
    reports = {
        k: cache.check_pathway(root, k, cache.aou_cache_bucket() if k == "aou" else None,
                               filesystem)
        for k in offered
    }
    if not reports:
        return None
    suggestion = preprocess_view.suggest_pathway(
        reports, has_recordings=cache.has_recordings(root, filesystem)
    )
    # Only a pathway whose own checks pass may read these files. "The closest
    # one" is the Preprocess tab's way of starting a conversation; here it
    # would mean handing a folder to a reader that has already said no.
    if suggestion.kind in (preprocess_view.SUGGEST_ONE, preprocess_view.SUGGEST_SEVERAL):
        return suggestion.key
    return None


def render(rec: recording_view.Recording, source_record, *, session: str | None = None) -> None:
    """Draw the Raw signal sub-tab for one recording.

    The session chosen above is read from its original recording; where none
    is named (a person with one session) or none matches, one is chosen here,
    since a window is read from one recording.
    """
    root = str(state.root())
    filesystem = state.filesystem()
    st.caption(
        "What the device recorded, under the canonical tables: every sample of the window, "
        "with what preprocessing stored for the same hours beneath it."
    )
    if preprocess_view.is_remote(root):
        st.info("The original recordings are read from this machine's disk, and this dataset "
                "is in cloud storage.")
        return
    pathway = pathway_of(root, filesystem)
    if pathway == "aou":
        st.info(raw_view.NO_RAW_SIGNAL)
        return
    if pathway not in raw_view.RAW_PATHWAYS:
        st.info(
            (raw_view.NO_READER if cache.has_recordings(root, filesystem)
             else "This dataset folder holds no original recordings (`sourcedata/`), so there "
                  "is nothing underneath the canonical tables to show.")
        )
        return

    try:
        sessions = cache.raw_sessions(root, pathway, rec.participant_id)
    except raw_view.RawNotReadable as exc:
        st.info(str(exc))
        return
    if not sessions:
        st.info(f"{rec.participant_id} has no original recordings in this folder, although "
                "their canonical tables are here.")
        return

    by_id = {s.session_id: s for s in sessions}
    if session in by_id:
        recording = by_id[session]
    else:
        if session:
            st.caption(f"No original recording in this folder is named {session}. "
                       "Choose one of this person's recordings here.")
        recording = _pick_session(sessions, rec.participant_id)
    frames, start, end = _read(root, pathway, rec, recording)
    if frames is None:
        return
    if not frames.frames:
        st.info("The device recorded nothing in these hours. Try another time or another day.")
        return

    canonical = {m: raw_view.canonical_window(rec, m, start, end) for m in frames.frames}
    fig = mpl.raw_figure(frames, start=start, end=end, canonical=canonical)
    st.pyplot(fig)
    st.caption(raw_view.window_note(frames))
    unusable = raw_view.eda_unusable_note(
        frames, rec, start, end, cache.read_qc_record(root, rec.participant_id, state.filesystem()).record
    )
    if unusable:
        st.info(unusable)
    missing = [raw_view.MODALITY_LABELS.get(m, m) for m, w in canonical.items() if w is None]
    if missing:
        st.caption("Nothing is stored in the canonical tables for: " + ", ".join(missing).lower()
                   + ". The raw samples are shown on their own.")

    def provenance() -> dict:
        return {
            "figure": "raw",
            "inputs": {
                "participant_id": rec.participant_id,
                "pathway": pathway,
                "session_id": recording.session_id,
                "start": f"{start:%Y-%m-%d %H:%M}",
                "end": f"{end:%Y-%m-%d %H:%M}",
                "modalities": sorted(frames.frames),
                "rates_hz": {m: round(r, 3) for m, r in frames.rates.items()},
                "time_axis": frames.time_axis,
                "epoch_length_s": rec.epoch_length_s,
            },
            "source": source_record(rec),
        }

    save_form.render(
        fig,
        key=_k("save"),
        tab=figures.TAB_RECORDING,
        participant_id=rec.participant_id,
        suggested_name=figures.suggest_name("raw", rec.participant_id, recording.session_id,
                                            f"{start:%Y-%m-%d}", f"{start:%H%M}"),
        provenance=provenance,
    )


def _pick_session(sessions, participant_id: str) -> raw_view.RawSession:
    if len(sessions) == 1:
        return sessions[0]
    by_id = {s.session_id: s for s in sessions}
    chosen = st.selectbox("Recording", list(by_id), format_func=lambda s: by_id[s].label(),
                          key=_k("session", participant_id))
    return by_id[chosen]


def _window(session: raw_view.RawSession, rec_first, rec_last) -> tuple[pd.Timestamp, pd.Timestamp]:
    """The window controls: a length, a day and an hour, all on the recording's own clock.

    Where the listing cannot say when a session ran -- an Axivity file states
    that only inside itself -- the days come from this participant's canonical
    tables, which cover the same recording.
    """
    first = (session.start or rec_first).normalize()
    last = max(first, (session.end or rec_last).normalize())
    c1, c2, c3 = st.columns([2, 2, 2])
    with c1:
        minutes = st.selectbox("Window", raw_view.WINDOW_MINUTES, index=1,
                               format_func=raw_view.window_words,
                               key=_k("minutes"))
    with c2:
        day = st.date_input("Day", value=first.date(), min_value=first.date(),
                            max_value=last.date(), key=_k("day", session.session_id))
    with c3:
        # Opens on the hour the session began, where that is known, so the
        # first thing drawn is the recording rather than the hours before it.
        # Keyed on the session so each one opens on its own.
        began = 12 if session.start is None else int(session.start.hour)
        hour = st.slider("Starting at", 0, 23, began, format="%d:00",
                         key=_k("hour", session.session_id))
    start = pd.Timestamp(day) + pd.Timedelta(hours=int(hour))
    return start, start + pd.Timedelta(minutes=int(minutes))


def _read(root: str, pathway: str, rec: recording_view.Recording, session: raw_view.RawSession):
    """Read the window, asking first where a read is a whole recording."""
    participant_id = rec.participant_id
    start, end = _window(session, rec.first_date, rec.last_date)
    cost = raw_view.read_cost(pathway, session)
    try:
        if raw_view.supports_windowed_read(pathway):
            min_block_s = None
            if pathway == "eplus":
                # Read fresh, not cached: a rebuild may change it.
                min_block_s = raw_view.recorded_min_block_s(root)
                if min_block_s is None:
                    st.info("The original recordings can be shown once this dataset's canonical "
                            "tables have been built on **Preprocess ▸ Canonical tables**: the "
                            "shortest stretch of recording that was kept is a setting of that "
                            "run, and it is needed to show the same samples here.")
                    return None, start, end
            return cache.raw_window(root, pathway, participant_id, session.session_id,
                                    start, end, min_block_s), start, end
        opened = st.session_state.get(_k("opened"))
        wanted = (root, participant_id, session.session_id)
        if opened != wanted:
            with st.container(border=True):
                st.markdown(f"**Reading this recording**: {cost.words}")
                if st.button(f"Read {participant_id} · {session.session_id}",
                             key=_k("open"), type="primary"):
                    st.session_state[_k("opened")] = wanted
                    st.rerun()
            return None, start, end
        whole = cache.raw_session_frames(root, pathway, participant_id, session.session_id)
        return raw_view.slice_frames(whole, start, end), start, end
    except raw_view.RawNotReadable as exc:
        st.warning(str(exc))
        return None, start, end
