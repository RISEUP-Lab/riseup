"""The Explore tab: one participant's recording, and the cohort.

**It renders; it decides nothing.** Which channels a person has, where a gap
is, what a wear state looks like and how a figure is saved are answered in
``riseup.viz``; this module lays them out and holds the controls.

Two sub-tabs, lazy like every tab strip:
**Cohort** (``explore_cohort``) and **Recording**, whose own strip is Signal,
Actigram and Coverage (here), Sleep, Features, Raw signal and Quality checks
(``explore_sleep``, ``explore_features``, ``explore_raw``, ``explore_quality``).
The participant, resolution and date window are widget keys *inside* this tab,
never global state: the root is the only thing another tab may read. The
participant list opens on its first person with a valid day
(``recording.opening_participant``), in the list's own order.

A person with two or more sessions gets **one** session choice, beside the
participant, and it always names one session (the first, to begin with): there
is no "all sessions", since sessions weeks apart drawn as one stretch of dates
would show the first and hide the rest. Every view but Coverage shows only that
session (``recording.only_session``); Coverage, a calendar, shows every session
together and says so, and Quality checks reads the person's one quality record,
which covers them all. **Compare these sessions**, beside the Compare switch,
sets the sessions side by side. A person with one session, or none (All of Us),
gets no choice.
A recording too long to draw legibly whole (``recording.needs_dates``: a year
of All of Us, never an E4 session) gets **one** dates choice the same way, a
start and a length, opening on its first ``recording.DEFAULT_SPAN_DAYS``;
Coverage shades those dates.
"""

from __future__ import annotations

import pandas as pd
import streamlit as st

from riseup.dashboard import cache
from riseup.dashboard import navigation
from riseup.dashboard import reset as reset_ui
from riseup.dashboard import save_form
from riseup.dashboard import state
from riseup.dashboard.tabs import explore_cohort
from riseup.dashboard.tabs import explore_compare
from riseup.dashboard.tabs import explore_features
from riseup.dashboard.tabs import explore_quality
from riseup.dashboard.tabs import explore_raw
from riseup.dashboard.tabs import explore_sleep
from riseup.viz import figures
from riseup.viz.render import mpl
from riseup.viz.views import actigram as actigram_view
from riseup.viz.views import compare as compare_view
from riseup.viz.views import coverage as coverage_view
from riseup.viz.views import features as features_view
from riseup.viz.views import recording as recording_view
from riseup.viz.views import signals as signals_view

_KEY = "riseup.explore"

#: Above this many participants the picker becomes a box to type an id into:
#: a selectbox ships every option to the browser, about a megabyte for a cohort of many thousands.
PICKER_MAX: int = 5_000


def render() -> None:
    """Draw the tab."""
    reset_ui.header("Explore", prefixes=("riseup.explore",), key="explore")
    if not state.has_root():
        st.info("Open a dataset on the **Dataset** tab first.", icon=":material/folder_open:")
        navigation.go_to("Dataset", where="no_dataset")
        return
    cohort_tab, recording_tab = st.tabs(
        ["Cohort", "Recording"], key=f"{_KEY}.view", on_change="rerun", default="Recording"
    )
    if cohort_tab.open:
        with cohort_tab:
            explore_cohort.render()
    if recording_tab.open:
        if not cohort_tab.open:
            explore_cohort.keep_filter(str(state.root()))
        with recording_tab:
            _render_recording()


def _resolution_label(seconds: int) -> str:
    return recording_view.resolution_label(seconds)


def _render_recording() -> None:
    root = str(state.root())
    filesystem = state.filesystem()
    try:
        lengths = cache.epoch_lengths(root, filesystem)
    except (FileNotFoundError, ValueError, OSError):
        lengths = []
    if not lengths:
        st.info(
            "This dataset has no canonical tables yet, so there is no recording to look "
            "at. The **Dataset** tab says what would produce them."
        )
        navigation.go_to("Dataset", where="no_tables")
        return

    left, right = st.columns([3, 1])
    with right:
        epoch_length_s = st.segmented_control(
            features_view.CONFIG_WORDS["epoch_length_s"][0],
            lengths,
            default=lengths[0],
            required=True,
            format_func=_resolution_label,
            key=f"{_KEY}.resolution",
        )
        comparing = st.toggle(
            "Compare", key=explore_compare.COMPARE_KEY,
            help="Look at two to four people, or sessions of one person, together.",
        )
        # Filled once the person is read: Compare these sessions goes here.
        beside_compare = st.container()
    try:
        participants = cache.list_participants(root, epoch_length_s, filesystem)
    except recording_view.StoreNotReadable as exc:
        st.warning(str(exc))
        return
    match = explore_cohort.current_match(root)
    if match is not None:
        kept = set(match["people"])
        everyone = len(participants)
        participants = tuple(p for p in participants if p in kept)
        note, clear = st.columns([4, 1])
        with note:
            st.caption(f"Filtered on the **Cohort** tab: {len(participants):,} of {everyone:,} "
                       "people with a recording.")
        with clear:
            st.button("Clear the filter", on_click=explore_cohort.clear_filter, args=(root,),
                      key=f"{_KEY}.clear_filter")
        if not participants:
            st.info("Nobody the filter keeps has a recording at this resolution.")
            return
    opened = st.session_state.pop(explore_cohort.OPEN_PARTICIPANT_KEY, None)
    if opened in set(participants):
        target = (f"{_KEY}.participant" if len(participants) <= PICKER_MAX
                  else f"{_KEY}.participant_typed")
        st.session_state[target] = opened
    with left:
        participant = _pick_participant(root, participants, filesystem)
    if participant is None:
        return

    try:
        rec = cache.load_recording(root, participant, epoch_length_s, filesystem)
    except recording_view.StoreNotReadable as exc:
        st.warning(str(exc))
        return

    # "Open in Recording" from the Cohort tab asks for the session its filter
    # matched; honoured only if the recording has a session of that name.
    pending = st.session_state.pop(explore_cohort.OPEN_SESSION_KEY, None)
    if pending and pending[0] == rec.participant_id and pending[1] in recording_view.named_sessions(rec):
        st.session_state[explore_compare.session_key(rec.participant_id)] = pending[1]
    plan = (explore_compare.plan_slots(root, participants, rec, epoch_length_s, filesystem)
            if comparing else None)
    sessions = recording_view.named_sessions(rec)
    if len(sessions) >= 2 and not comparing:
        with beside_compare:
            st.button(
                "Compare these sessions", icon=":material/compare:",
                on_click=explore_compare.compare_sessions, args=(rec.participant_id, sessions),
                key=f"{_KEY}.compare_sessions", width="stretch",
                help=f"Sets {rec.participant_id}'s sessions side by side, up to "
                f"{compare_view.MAX_SLOTS}, one in each slot.",
            )
    with left:
        session = _pick_session(rec, plan.others(None) if plan else ())
    whole = recording_view.only_session(rec, session) if session else rec
    long_others = plan.long_others() if plan else []
    n_days, dates = None, None
    if recording_view.needs_dates(whole) or long_others:
        # The page's whole width: six lengths do not fit beside the resolution.
        n_days, dates = _pick_dates(whole, session, long_others)
    shown = whole
    if dates is not None:
        try:
            shown = recording_view.only_dates(whole, dates[0], n_days)
        except ValueError as exc:
            st.info(f"{exc} Choose another start.")
            return

    slots = None
    if comparing:
        slots = explore_compare.render_slots(plan, participants, main=shown, main_dates=dates,
                                             n_days=n_days)
    # Labels a person has but that cannot be drawn say so, whichever view is open.
    for who, drawn in ([(s.slot.label(), s.rec) for s in slots] if slots else [(None, rec)]):
        note = recording_view.labels_note(drawn)
        if note:
            st.warning(f"{who}: {note}" if who else note)

    (signal_tab, actigram_tab, coverage_tab, sleep_tab, features_tab, raw_tab,
     quality_tab) = st.tabs(
        ["Signal", "Actigram", "Coverage", "Sleep", "Features", "Raw signal", "Quality checks"],
        key=f"{_KEY}.recording_view", on_change="rerun",
    )
    if comparing:
        _render_compare(slots, signal_tab, actigram_tab, coverage_tab, sleep_tab, features_tab,
                        (raw_tab, quality_tab))
        return
    if signal_tab.open:
        with signal_tab:
            _render_signal(shown, session, dates)
    if actigram_tab.open:
        with actigram_tab:
            _render_actigram(shown, session, dates)
    if coverage_tab.open:
        with coverage_tab:
            _render_coverage(rec, session, dates)
    if sleep_tab.open:
        with sleep_tab:
            explore_sleep.render(shown, _source_record, session=session, dates=dates)
    if features_tab.open:
        with features_tab:
            explore_features.render(shown, _source_record, session=session, dates=dates)
    if raw_tab.open:
        with raw_tab:
            explore_raw.render(shown, _source_record, session=session)
    if quality_tab.open:
        with quality_tab:
            explore_quality.render(rec, session=session)


def _render_compare(slots, signal_tab, actigram_tab, coverage_tab, sleep_tab, features_tab,
                    single_only) -> None:
    """The sub-tabs in compare mode: five compare, Raw signal and Quality checks say how to see them."""
    for tab in single_only:
        if tab.open:
            with tab:
                st.info(explore_compare.SINGLE_ONLY)
    if slots is None:
        return
    if signal_tab.open:
        with signal_tab:
            explore_compare.render_signal(slots, _source_record)
    if actigram_tab.open:
        with actigram_tab:
            explore_compare.render_actigram(slots, _source_record)
    if coverage_tab.open:
        with coverage_tab:
            explore_compare.render_coverage(slots, _source_record, GAP_BUDGETS)
    if sleep_tab.open:
        with sleep_tab:
            explore_sleep.render_compare(slots, _source_record)
    if features_tab.open:
        with features_tab:
            explore_features.render_compare(slots, _source_record)


def _pick_participant(root: str, participants: tuple[str, ...], filesystem) -> str | None:
    if not participants:
        st.info("Nobody has epochs at this resolution.")
        return None
    if len(participants) <= PICKER_MAX:
        key = f"{_KEY}.participant"
        # Opens on the first person with a valid day (``recording.opening_participant``), set as
        # the key's state only where it holds nobody in this list, so a person picked, or opened
        # from the Cohort tab, stays picked. Not an ``index=``: Streamlit warns of a widget given
        # one beside a state set that way (``pane.start``).
        if st.session_state.get(key) not in participants:
            st.session_state[key] = cache.opening_participant(root, participants, filesystem)
        return st.selectbox(f"Participant ({len(participants):,})", participants, key=key)
    typed = st.text_input(
        f"Participant id ({len(participants):,} in this dataset)",
        key=f"{_KEY}.participant_typed",
        placeholder="type an id",
    ).strip()
    if not typed:
        return None
    if typed not in set(participants):
        st.warning(f"No participant `{typed}` has epochs at this resolution.")
        return None
    return typed


# --- Signal ------------------------------------------------------------------


def _render_signal(rec: recording_view.Recording, session: str | None, dates) -> None:
    """``rec`` is already confined to ``session`` and ``dates`` when they are chosen."""
    if not rec.channels:
        st.info(f"{rec.participant_id} has no channel with values at this resolution.")
        return
    first, last = signals_view.window_starts(rec)
    c1, c2, c3 = st.columns([3, 1.3, 1.7])
    with c1:
        channels = st.multiselect(
            "Channels",
            rec.channels,
            default=list(signals_view.default_channels(rec)),
            max_selections=signals_view.MAX_PANELS,
            format_func=lambda c: recording_view.channel_label(c),
            key=f"{_KEY}.channels.{rec.participant_id}",
        )
    with c2:
        start = st.date_input(
            "From",
            value=first.date(),
            min_value=first.date(),
            max_value=last.date(),
            # Keyed on the session and where the dates start too, so choosing
            # either moves the window to it.
            key=f"{_KEY}.start.{rec.participant_id}.{session or ''}.{first:%Y%m%d}",
        )
    with c3:
        n_days = st.segmented_control(
            "Days",
            signals_view.WINDOW_DAYS,
            default=3,
            required=True,
            key=f"{_KEY}.days",
        )
    available = signals_view.available_overlays(rec)
    overlays = []
    if available:
        overlays = st.pills(
            "Overlays",
            available,
            selection_mode="multi",
            default=list(available),
            # Keyed on what is offered: another person may be offered less.
            key=f"{_KEY}.overlays.{'|'.join(available)}",
            help="Wear is always shown. Only what this person's recording has is offered.",
        )
    if not channels:
        st.info("Choose at least one channel.")
        return

    window = signals_view.signal_window(
        rec, channels, start=pd.Timestamp(start), n_days=n_days
    )
    fig = mpl.signal_figure(
        window,
        title=compare_view.Slot(rec.participant_id, session).label(),
        sleep=signals_view.OVERLAY_SLEEP in overlays,
        stages=signals_view.OVERLAY_STAGES in overlays,
        labels=signals_view.OVERLAY_LABELS in overlays,
        valid_days=signals_view.OVERLAY_VALID_DAYS in overlays,
    )
    st.pyplot(fig)
    absent = signals_view.overlays_absent_from(window, overlays)
    if absent:
        st.caption(
            "Nothing to show in these days for: " + ", ".join(a.lower() for a in absent)
            + ". This person has them on other days."
        )

    def provenance() -> dict:
        return {
            "figure": "signal",
            "inputs": {
                "participant_id": rec.participant_id,
                "session_id": session,
                "dates": explore_compare.dates_record(dates),
                "epoch_length_s": rec.epoch_length_s,
                "channels": list(channels),
                "start": f"{window.start:%Y-%m-%d}",
                "n_days": int(n_days),
                "overlays": sorted(overlays),
            },
            "source": _source_record(rec),
        }

    save_form.render(
        fig,
        key=f"{_KEY}.save.signal",
        tab=figures.TAB_RECORDING,
        participant_id=rec.participant_id,
        suggested_name=figures.suggest_name(
            "signal", rec.participant_id, "_".join(channels), f"{window.start:%Y-%m-%d}",
            f"{n_days}d",
        ),
        provenance=provenance,
    )


def _pick_session(rec: recording_view.Recording, others) -> str | None:
    """The one session every view but Coverage shows; ``None`` when there is nothing to choose.

    Offered only when the person has two or more sessions: with one there is
    nothing to choose, and on a dataset with no sessions (AoU) nothing to name.
    It always names one session, the first to begin with. While comparing it
    is slot 1's session, so it leaves out what ``others`` (the other slots)
    already show.
    """
    sessions = recording_view.named_sessions(rec)
    if len(sessions) < 2:
        return None
    words = recording_view.session_choice_words(rec)
    key = explore_compare.session_key(rec.participant_id)
    options = [o for o in compare_view.session_options(rec.participant_id, sessions, others)
               if o is not None] or list(sessions)
    if st.session_state.get(key) not in options:
        st.session_state[key] = options[0]

    return st.selectbox(
        f"Session ({len(sessions)})",
        options,
        format_func=lambda option: words.get(option, option),
        key=key,
        help="Every view shows only this session, except Coverage, which shows all of this "
        "person's sessions together, and Quality checks, whose record covers them all. To set "
        "the sessions side by side, press **Compare these sessions**, beside the Compare switch.",
    )


#: The shared length's widget key: one length for every slot of a comparison.
DATES_LENGTH_KEY: str = f"{_KEY}.dates_length"


def _pick_dates(rec: recording_view.Recording, session: str | None, long_others) -> tuple:
    """The dates every view but Coverage and Quality checks shows: ``(n_days, (first, end))``.

    Drawn only when ``rec`` or another slot of a comparison (``long_others``)
    is too long to draw legibly whole. A start for this person, when ``rec`` is
    one of them, and a length every slot shares; the whole recording gives
    ``(None, None)``.
    """
    own = recording_view.needs_dates(rec)
    lengths = recording_view.span_lengths(*([rec] if own else []), *long_others)
    # The whole recording is 0 here: a widget's None means nothing chosen.
    options = [n or 0 for n in lengths]
    held = st.session_state.get(DATES_LENGTH_KEY)
    if held not in options:
        default = recording_view.DEFAULT_SPAN_DAYS
        st.session_state[DATES_LENGTH_KEY] = default if default in options else 0
    c1, c2 = st.columns([1, 4])
    with c2:
        n_days = st.segmented_control(
            "Length", options, required=True, key=DATES_LENGTH_KEY,
            format_func=lambda n: recording_view.span_words(n or None),
            help="This recording is too long to draw every day legibly at once, so the views "
            "show a stretch of it. Coverage always shows the whole recording, with these "
            "dates shaded.",
        )
    if not own:
        return n_days or None, None
    with c1:
        start = st.date_input(
            "Show from", value=rec.first_date.date(), min_value=rec.first_date.date(),
            max_value=rec.last_date.date(), disabled=not n_days,
            key=f"{_KEY}.dates_from.{rec.participant_id}.{session or ''}",
        )
    if not n_days:
        return None, None
    first = pd.Timestamp(start)
    return n_days, (first, first + pd.Timedelta(days=n_days))


# --- Actigram -------------------------------------------------------------------

#: The actigram in a clinical researcher's words. Prose, so it lives here;
#: every claim in it is a behaviour of ``viz.views.actigram`` and
#: ``viz.render.mpl.actigram_figure``.
ACTIGRAM_GUIDE: str = """
An actigram puts a whole recording on one page. **Each row is one day**, read top to
bottom; **across the row is the time of day**, from midnight to midnight; and **the colour
of each cell is the chosen channel** at that time -- darker is higher. Nothing is averaged:
every cell is one recorded interval.

Read it *down* the page, looking for patterns that repeat from day to day. For movement,
steps or pulse rate:

- **A pale band at the same time every night** usually reflects a regular sleep schedule. Detected sleep
  episodes are outlined. (Temperature can run the other way, and is often higher at night.)
- **A band that drifts or jumps from row to row** may be a shifting or irregular daily rhythm.
- **Colour scattered through the night band** may be broken or restless sleep.
- **Dotted grey cells** are times with no recording at all -- not zero activity. The
  first and last days are usually partly dotted.
- **White cells** are recorded times with no value for this particular channel.
- **A row with text across it** is a gap between recordings: *no device issued* between
  two separate recording periods, or *no data recorded* where the device should have been
  collecting.

The narrower grid on the right shows, for the same cells, whether the device was **worn**,
**not worn**, or **not known** (hatched -- the device could not tell). Where the dataset has
them, the thin strip on the left shows the **label** for each day and the one on the right
whether the day counts as a **valid day**.

A night crosses midnight, so it is split across two rows: its sleep starts at the right end
of one row and continues at the left of the next.
"""

_SCALES = {
    actigram_view.SCALE_PERCENTILE_KIND: "This person's range",
    actigram_view.SCALE_FIXED_KIND: "Fixed for this channel",
}


def _render_actigram(rec: recording_view.Recording, session: str | None, dates) -> None:
    """``rec`` is already confined to ``session`` and ``dates`` when they are chosen."""
    if not rec.channels:
        st.info(f"{rec.participant_id} has no channel with values at this resolution.")
        return
    # The scale's two choices are the widest control: give them the room.
    c1, c2, c3 = st.columns([2, 3, 1])
    with c1:
        channel = st.selectbox(
            "Channel",
            rec.channels,
            format_func=lambda c: recording_view.channel_label(c),
            key=f"{_KEY}.actigram_channel.{rec.participant_id}",
        )
    with c2:
        scale = st.segmented_control(
            "Colour scale",
            list(_SCALES),
            default=actigram_view.SCALE_PERCENTILE_KIND,
            required=True,
            format_func=_SCALES.get,
            key=f"{_KEY}.actigram_scale",
            help="This person's range clips at their 99th percentile, so one spike does not "
            "wash out the rest. A fixed scale lets you compare two people.",
        )
    with c3:
        log = st.toggle("Log scale", key=f"{_KEY}.actigram_log",
                        help="For a skewed channel such as movement or steps.")
    gram = actigram_view.actigram(rec, channel, scale=scale, log=log)
    title = compare_view.Slot(rec.participant_id, session).label()
    with st.expander("How to read an actigram", icon=":material/help:"):
        st.markdown(ACTIGRAM_GUIDE)
    # Its image is kept (``cache.actigram_png``): encoding a year of rows took most of each rerun. The figure itself
    # is drawn only to be saved, when the save is asked for.
    cache.show_png(cache.actigram_png(gram, title=title))

    def provenance() -> dict:
        return {
            "figure": "actigram",
            "inputs": {
                "participant_id": rec.participant_id,
                "session_id": session,
                "dates": explore_compare.dates_record(dates),
                "epoch_length_s": rec.epoch_length_s,
                "channel": channel,
                "scale": {"kind": gram.scale.kind, "vmin": gram.scale.vmin,
                          "vmax": gram.scale.vmax, "log": gram.scale.log},
                "gap_collapse_days": actigram_view.GAP_COLLAPSE_DAYS,
            },
            "source": _source_record(rec),
        }

    save_form.render(
        lambda: mpl.actigram_figure(gram, title=title),
        key=f"{_KEY}.save.actigram",
        tab=figures.TAB_RECORDING,
        participant_id=rec.participant_id,
        suggested_name=figures.suggest_name(
            "actigram", rec.participant_id, session, channel, _resolution_label(rec.epoch_length_s),
            f"{rec.first_date:%Y-%m-%d}", "to", f"{rec.last_date:%Y-%m-%d}",
        ),
        provenance=provenance,
    )


# --- Coverage -------------------------------------------------------------------

#: Gap budgets offered for the blocks lane. None is preselected: the budget
#: decides what a model treats as continuous, and has no default anywhere.
GAP_BUDGETS: tuple[int, ...] = coverage_view.GAP_CHOICES


def _render_coverage(rec: recording_view.Recording, session: str | None, dates) -> None:
    """Always the whole recording, every session: where each session sits is what this view is for.

    The session picked above is not applied here, and the page says so. The
    dates the other views show, when a long recording is shown a stretch at a
    time, are shaded.
    """
    if session:
        n = len(recording_view.named_sessions(rec))
        st.caption(f"Coverage shows all {n} of {rec.participant_id}'s sessions together; the "
                   "session picked above applies to the other views.")
    if dates is not None:
        st.caption("The yellow band is the dates the other views show.")
    budget = st.selectbox(
        coverage_view.GAP_LABEL,
        GAP_BUDGETS,
        index=None,
        placeholder=coverage_view.GAP_PLACEHOLDER,
        format_func=coverage_view.gap_words,
        key=f"{_KEY}.coverage_budget",
        help=coverage_view.GAP_HELP,
    )
    cov = coverage_view.coverage(rec, max_gap_days=budget)
    fig = mpl.coverage_figure(cov, shown=dates)
    st.pyplot(fig)

    def provenance() -> dict:
        return {
            "figure": "coverage",
            "inputs": {
                "participant_id": rec.participant_id,
                "epoch_length_s": rec.epoch_length_s,
                "max_gap_days": budget,
                "dates_shaded": explore_compare.dates_record(dates),
            },
            "source": _source_record(rec),
        }

    save_form.render(
        fig,
        key=f"{_KEY}.save.coverage",
        tab=figures.TAB_RECORDING,
        participant_id=rec.participant_id,
        suggested_name=figures.suggest_name(
            "coverage", rec.participant_id, _resolution_label(rec.epoch_length_s),
            None if budget is None else f"budget{budget}",
        ),
        provenance=provenance,
    )


def _source_record(rec: recording_view.Recording) -> dict:
    """The files this figure was drawn from, each with a content hash."""
    return {
        "tables": [
            {
                "table": table,
                "file": figures.relative_to_root(state.root(), path),
                "fingerprint": figures.fingerprint(path, state.filesystem()),
            }
            for table, path in rec.files
        ]
    }
