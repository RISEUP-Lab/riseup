"""Explore ▸ Recording, compare mode: two to four people, or sessions of one person.

**It renders; it decides nothing.** Which channels every slot shares, the
shared value range, the fixed colour scale, which slots overlap and what each
slot may still show are :mod:`riseup.viz.views.compare`; a slot confined to one
session is ``recording.only_session``. Signal, Actigram and Coverage are drawn
here; Sleep and Features by their own modules (``explore_sleep.render_compare``,
``explore_features.render_compare``) with the helpers below.

The slots are Explore's own widget state. Slot 1 is the main participant and
the session and dates chosen beside them; the others are added here (one at a
time, or **Add this person's other sessions**), filled by **Compare these
sessions** beside the Compare switch, or filled by the Cohort tab's
**Compare**. A slot of a person with two or more sessions is always one of
them. A long recording is shown a stretch at a time: one length for every
slot, chosen above, and a start for each (``recording.only_dates``).
"""

from __future__ import annotations

import dataclasses

import pandas as pd
import streamlit as st

from riseup.dashboard import cache
from riseup.dashboard import save_form
from riseup.dashboard.tabs import explore_cohort
from riseup.viz import figures
from riseup.viz.render import mpl
from riseup.viz.views import actigram as actigram_view
from riseup.viz.views import compare as compare_view
from riseup.viz.views import coverage as coverage_view
from riseup.viz.views import recording as recording_view
from riseup.viz.views import signals as signals_view

_KEY = "riseup.explore"
COMPARE_KEY = f"{_KEY}.compare"
N_SLOTS_KEY = f"{_KEY}.n_slots"
LAYOUT_KEY = f"{_KEY}.compare.layout"

#: Dates shown from a long recording: its first day and the day after its last.
Dates = tuple[pd.Timestamp, pd.Timestamp]


def dates_record(dates: Dates | None) -> dict | None:
    """The dates a figure shows, for its saved record; ``None`` for all of them."""
    if dates is None:
        return None
    return {"from": f"{dates[0]:%Y-%m-%d}", "to": f"{dates[1] - pd.Timedelta(days=1):%Y-%m-%d}"}


@dataclasses.dataclass(frozen=True)
class Shown:
    """One slot of a comparison as the views draw it.

    Attributes
    ----------
    slot : Slot
    rec : Recording
        The slot's session, within its dates: what Signal, Actigram, Sleep and
        Features draw.
    whole : Recording
        The slot's session, every date.
    person : Recording
        The slot person's whole recording, every session: what Coverage draws.
    dates : (Timestamp, Timestamp) or None
        The dates shown, shaded on Coverage; ``None`` when all of them are.
    """

    slot: compare_view.Slot
    rec: recording_view.Recording
    whole: recording_view.Recording
    person: recording_view.Recording
    dates: Dates | None


def slot_key(i: int, name: str) -> str:
    """Widget key of slot ``i`` (2 and up; slot 1 is the main picker)."""
    return f"{_KEY}.slot{i}.{name}"


def session_key(participant_id: str) -> str:
    """Widget key of the main participant's session picker, which is slot 1's session too."""
    return f"{_KEY}.session.{participant_id}"


def fill_slots(people: list[str]) -> None:
    """Compare these people: the first is the main participant, the rest fill slots 2 and up.

    For a callback (the Cohort tab's **Compare**): widget values can be set
    only before the widgets are drawn.
    """
    st.session_state[COMPARE_KEY] = True
    st.session_state[explore_cohort.OPEN_PARTICIPANT_KEY] = people[0]
    st.session_state[N_SLOTS_KEY] = len(people)
    for i, pid in enumerate(people[1:], start=2):
        st.session_state[slot_key(i, "participant")] = pid
        # No session named: each slot opens on its person's first session
        # (``compare.resolve_slots``), or their whole recording when they have one.
        st.session_state.pop(slot_key(i, "session"), None)


def compare_sessions(participant_id: str, sessions: tuple[str, ...]) -> None:
    """Compare one person's sessions: the first in slot 1, the next ones in slots 2 and up.

    Up to ``compare.MAX_SLOTS``; the slots' session pickers reach the rest.
    For a callback, like :func:`fill_slots`.
    """
    n = min(len(sessions), compare_view.MAX_SLOTS)
    st.session_state[COMPARE_KEY] = True
    st.session_state[N_SLOTS_KEY] = n
    st.session_state[session_key(participant_id)] = sessions[0]
    for i, session in enumerate(sessions[1:n], start=2):
        st.session_state[slot_key(i, "participant")] = participant_id
        st.session_state[slot_key(i, "session")] = session


def add_sessions(participant_id: str, sessions: tuple[str, ...]) -> None:
    """Put these sessions of one person in new slots after the last one.

    For the **Add this person's other sessions** callback; ``sessions`` is
    ``compare.sessions_to_add``, so they fit.
    """
    n = st.session_state.get(N_SLOTS_KEY, 2)
    for i, session in enumerate(sessions, start=n + 1):
        st.session_state[slot_key(i, "participant")] = participant_id
        st.session_state[slot_key(i, "session")] = session
    st.session_state[N_SLOTS_KEY] = n + len(sessions)


def _add_slot(default: str) -> None:
    n = st.session_state.get(N_SLOTS_KEY, 2) + 1
    st.session_state[N_SLOTS_KEY] = n
    st.session_state[slot_key(n, "participant")] = default
    st.session_state.pop(slot_key(n, "session"), None)


def _remove_slot(i: int) -> None:
    n = st.session_state.get(N_SLOTS_KEY, 2)
    for j in range(i, n):
        for name in ("participant", "session"):
            st.session_state[slot_key(j, name)] = st.session_state.get(slot_key(j + 1, name))
    for name in ("participant", "session"):
        st.session_state.pop(slot_key(n, name), None)
    for j in range(i, n):  # a slot moved up with no session holds none
        if st.session_state.get(slot_key(j, "session")) is None:
            st.session_state.pop(slot_key(j, "session"), None)
    st.session_state[N_SLOTS_KEY] = max(2, n - 1)
    if n - 1 < 2:
        st.session_state[COMPARE_KEY] = False


def _held_session(key: str) -> str | None:
    value = st.session_state.get(key)
    return None if value is None else str(value)


@dataclasses.dataclass
class SlotPlan:
    """What each slot holds this run, worked out before any slot's widget is drawn.

    Attributes
    ----------
    slots : list of Slot
        The main participant first, then each readable slot, moved off any
        earlier slot it overlapped (``compare.resolve_slots``).
    index : list of int
        The widget index (2 and up) of each slot after the first.
    recs : dict
        Each slot person's whole recording.
    problems : dict
        A slot left out of ``slots``, by widget index, with what is wrong.
    typed : bool
        Slots take a typed id, the list being too long to offer.
    """

    slots: list[compare_view.Slot]
    index: list[int]
    recs: dict[str, recording_view.Recording]
    problems: dict[int, str]
    typed: bool

    @property
    def sessions_of(self) -> dict[str, tuple[str, ...]]:
        return {p: recording_view.named_sessions(r) for p, r in self.recs.items()}

    def others(self, i: int | None) -> list[compare_view.Slot]:
        """Every slot but the one at widget index ``i`` (``None``: the main participant's)."""
        keep = [slot for slot, j in zip(self.slots[1:], self.index) if j != i]
        return keep if i is None else [self.slots[0], *keep]

    def whole(self, slot: compare_view.Slot) -> recording_view.Recording:
        """The slot's recording, confined to its session."""
        rec = self.recs[slot.participant_id]
        return recording_view.only_session(rec, slot.session) if slot.session else rec

    def long_others(self) -> list[recording_view.Recording]:
        """The slots after the first whose recording is too long to draw whole."""
        return [w for w in (self.whole(s) for s in self.slots[1:]) if recording_view.needs_dates(w)]


def plan_slots(
    root: str, participants: tuple[str, ...], main: recording_view.Recording,
    epoch_length_s: int, filesystem,
) -> SlotPlan:
    """Read what every slot holds and move any slot that overlaps an earlier one.

    Called before the main session picker is drawn, so a moved value can still
    be written into its widget, and so that picker can leave out what the other
    slots show.
    """
    from riseup.dashboard.tabs.explore import PICKER_MAX

    n = st.session_state.setdefault(N_SLOTS_KEY, 2)
    typed = len(participants) > PICKER_MAX
    known = set(participants)
    others = [p for p in participants if p != main.participant_id]
    default = others[0] if others else main.participant_id
    recs = {main.participant_id: main}
    wanted = [compare_view.Slot(main.participant_id, _held_session(session_key(main.participant_id)))]
    index: list[int] = []
    problems: dict[int, str] = {}
    for i in range(2, n + 1):
        key = slot_key(i, "participant")
        # A picker can only hold one of its options, so a stale value is
        # replaced. A typed id is the user's own words: only an empty slot
        # is filled, and a mistyped id is said rather than swapped for
        # somebody else.
        held = st.session_state.get(key)
        if (not held) if typed else (held not in known):
            st.session_state[key] = held = default
        pid = str(held).strip()
        if pid not in known:
            problems[i] = f"No participant `{pid}` has epochs at this resolution."
            continue
        try:
            recs.setdefault(pid, cache.load_recording(root, pid, epoch_length_s, filesystem))
        except recording_view.StoreNotReadable as exc:
            problems[i] = str(exc)
            continue
        index.append(i)
        wanted.append(compare_view.Slot(pid, _held_session(slot_key(i, "session"))))
    sessions_of = {p: recording_view.named_sessions(r) for p, r in recs.items()}
    slots = compare_view.resolve_slots(wanted, sessions_of, participants, keep_people=typed)
    for i, slot in zip(index, slots[1:]):
        if slot.participant_id not in recs:  # moved onto somebody new
            recs[slot.participant_id] = cache.load_recording(
                root, slot.participant_id, epoch_length_s, filesystem)
        if not typed:
            st.session_state[slot_key(i, "participant")] = slot.participant_id
        if slot.session:
            st.session_state[slot_key(i, "session")] = slot.session
        else:
            st.session_state.pop(slot_key(i, "session"), None)
    if slots[0].session:  # the main picker is drawn after this, so it can still be set
        st.session_state[session_key(main.participant_id)] = slots[0].session
    return SlotPlan(slots, index, recs, problems, typed)


def render_slots(
    plan: SlotPlan, participants: tuple[str, ...], *,
    main: recording_view.Recording, main_dates: Dates | None, n_days: int | None,
) -> list[Shown] | None:
    """The slot controls; returns each slot as the views draw it.

    ``main`` is the main participant as shown (session and dates applied) and
    ``main_dates`` its dates; ``n_days`` is the length every long slot shows,
    ``None`` for all of it.
    """
    n = st.session_state.get(N_SLOTS_KEY, 2)
    sessions_of = plan.sessions_of
    by_index = dict(zip(plan.index, plan.slots[1:]))
    first = plan.slots[0]
    out = [Shown(first, main, plan.whole(first), plan.recs[first.participant_id], main_dates)]
    with st.container(border=True):
        st.markdown("**Compare**: each person keeps their own dates; values share one scale.")
        st.markdown(f"{compare_view.SLOT_MARKS[0]} **{first.label()}** · chosen above")
        too_many = compare_view.too_many_sessions_note(len(sessions_of.get(first.participant_id, ())))
        if too_many:
            st.info(too_many)
        if n_days and plan.long_others():
            st.caption(f"A long recording shows {recording_view.span_words(n_days)} (chosen above) "
                       "from the date in its row.")
        for i in range(2, n + 1):
            # Each slot marked as the first is (①, ②, ...), its pickers named by that mark.
            mark = compare_view.SLOT_MARKS[i - 1]
            c0, c1, c2, c3, c4 = st.columns([0.3, 2, 2, 2, 1], vertical_alignment="center")
            c0.markdown(mark)
            key = slot_key(i, "participant")
            # Drawn first, so a slot that cannot be read can still be removed.
            with c4:
                st.button("✕", key=slot_key(i, "remove"), help="Remove from the comparison",
                          on_click=_remove_slot, args=(i,))
            others = plan.others(i)
            with c1:
                if plan.typed:
                    st.text_input(f"{mark} Person", key=key, label_visibility="collapsed")
                else:
                    # Only people with something left to show: a recording is
                    # never compared with itself.
                    offered = compare_view.people_options(participants, sessions_of, others)
                    held = st.session_state.get(key)
                    if held not in offered:  # nowhere else to go; check_slots says why
                        offered = (held, *offered)
                    st.selectbox(f"{mark} Person", offered, key=key, label_visibility="collapsed")
            if i in plan.problems:
                st.warning(plan.problems[i])
                continue
            slot = by_index[i]
            sessions = sessions_of.get(slot.participant_id, ())
            if len(sessions) >= 2:
                with c2:
                    options = compare_view.session_options(slot.participant_id, sessions, others)
                    if slot.session not in options:
                        options = (slot.session, *options)
                    # Dated as Recording's own session picker dates them.
                    words = recording_view.session_choice_words(plan.recs[slot.participant_id])
                    st.selectbox(f"{mark} Session", options, key=slot_key(i, "session"),
                                 format_func=lambda o, words=words: words.get(o, o) if o else "the whole recording",
                                 label_visibility="collapsed")
            whole = plan.whole(slot)
            rec, dates = whole, None
            if n_days and recording_view.needs_dates(whole):
                with c3:
                    start = st.date_input(
                        f"From ({slot.label()})", value=whole.first_date.date(),
                        min_value=whole.first_date.date(), max_value=whole.last_date.date(),
                        key=slot_key(i, f"from.{slot.participant_id}.{slot.session or ''}"),
                        label_visibility="collapsed",
                    )
                dates = (pd.Timestamp(start), pd.Timestamp(start) + pd.Timedelta(days=n_days))
                try:
                    rec = recording_view.only_dates(whole, dates[0], n_days)
                except ValueError as exc:
                    st.warning(f"{exc} Choose another start.")
                    return None
            out.append(Shown(slot, rec, whole, plan.recs[slot.participant_id], dates))
        add, layout = st.columns([1, 1])
        if n < compare_view.MAX_SLOTS:
            # A new slot opens on somebody not already compared.
            taken = {slot.participant_id for slot in plan.slots}
            unused = next((p for p in participants if p not in taken), first.participant_id)
            more = (compare_view.sessions_to_add(
                first.participant_id, sessions_of.get(first.participant_id, ()), plan.slots)
                if not plan.problems else ())
            with add:
                st.button("+ Add a person or session", on_click=_add_slot, args=(unused,),
                          key=f"{_KEY}.add_slot")
                if more:
                    st.button(
                        "+ Add this person's other sessions", on_click=add_sessions,
                        args=(first.participant_id, more), key=f"{_KEY}.add_sessions",
                        help=f"Puts {first.participant_id}'s sessions not yet compared in the "
                        f"free slots, up to {compare_view.MAX_SLOTS} in all.",
                    )
        with layout:
            st.segmented_control(
                "Layout", list(compare_view.LAYOUTS), default=compare_view.LAYOUT_STACKED,
                required=True, format_func=compare_view.LAYOUT_LABELS.get, key=LAYOUT_KEY,
                help="How Signal, Actigram, Sleep and Features set out the people or sessions: "
                "one above the other, or two to a row. Coverage timelines are always one above "
                "the other.",
            )
    try:
        compare_view.check_slots(plan.slots)
    except ValueError as exc:
        st.warning(str(exc))
        return None
    return out


def layout() -> str:
    """The layout chosen in the compare box."""
    return st.session_state.get(LAYOUT_KEY) or compare_view.LAYOUT_STACKED


def titles(slots: list[Shown]) -> list[str]:
    """Each slot's figure title."""
    return [s.slot.label() for s in slots]


def source(slots: list[Shown], source_record) -> dict:
    """The files every slot's figure was drawn from, for a saved record."""
    tables = []
    for s in slots:
        tables.extend(source_record(s.rec)["tables"])
    return {"tables": tables}


def name_parts(slots: list[Shown]) -> list[str]:
    """What a saved comparison's suggested name says: each person once, then their sessions."""
    sessions: dict[str, list[str]] = {}
    for s in slots:
        sessions.setdefault(s.slot.participant_id, [])
        if s.slot.session:
            sessions[s.slot.participant_id].append(s.slot.session)
    return [part for pid, named in sessions.items() for part in (pid, *named)]


def slots_record(slots: list[Shown]) -> list[dict]:
    """Each slot's person, session and dates, for a saved record."""
    return [{"participant_id": s.slot.participant_id, "session_id": s.slot.session,
             "dates": dates_record(s.dates)} for s in slots]


def render_signal(slots, source_record) -> None:
    """Signal, one figure per slot, on shared value ranges, laid out as the box says."""
    recs = [s.rec for s in slots]
    shared = compare_view.shared_channels(recs)
    if not shared.channels:
        st.info("These recordings have no channel in common. " + (shared.note() or ""))
        return
    c1, c2 = st.columns([3, 2])
    with c1:
        channels = st.multiselect(
            "Channels", shared.channels, default=list(shared.channels[:1]),
            max_selections=signals_view.MAX_PANELS,
            format_func=lambda c: recording_view.CHANNEL_LABELS.get(c, c),
            key=f"{_KEY}.compare.channels",
        )
    with c2:
        n_days = st.segmented_control("Days", signals_view.WINDOW_DAYS, default=3, required=True,
                                      key=f"{_KEY}.compare.days")
    available = [o for o in signals_view.OVERLAYS
                 if any(o in signals_view.available_overlays(r) for r in recs)]
    overlays = st.pills("Overlays", available, selection_mode="multi", default=available,
                        key=f"{_KEY}.compare.overlays.{'|'.join(available)}") if available else []
    if not channels:
        st.info("Choose at least one channel.")
        return
    windows = []
    cols = st.columns(len(slots))
    for col, shown in zip(cols, slots):
        slot, rec = shown.slot, shown.rec
        first, last = signals_view.window_starts(rec)
        with col:
            start = st.date_input(
                f"From ({slot.label()})", value=first.date(), min_value=first.date(),
                max_value=last.date(),
                # Keyed on where the slot starts too, so new dates move the window.
                key=f"{_KEY}.compare.start.{slot.participant_id}.{slot.session or ''}.{first:%Y%m%d}",
            )
        windows.append(signals_view.signal_window(rec, channels, start=pd.Timestamp(start),
                                                  n_days=n_days))
    flags = dict(
        sleep=signals_view.OVERLAY_SLEEP in overlays,
        stages=signals_view.OVERLAY_STAGES in overlays,
        labels=signals_view.OVERLAY_LABELS in overlays,
        valid_days=signals_view.OVERLAY_VALID_DAYS in overlays,
    )
    chosen_layout = layout()
    fig = mpl.compare_signal_figure(windows, titles(slots),
                                    ylims=compare_view.value_limits(windows),
                                    per_row=compare_view.LAYOUTS[chosen_layout], **flags)
    st.pyplot(fig)
    notes(compare_view.SIGNAL_NOTE, shared.note(), compare_view.devices_differ(recs))

    save_form.render(
        fig, key=f"{_KEY}.save.compare_signal", tab=figures.TAB_RECORDING,
        participant_id=slots[0].slot.participant_id,
        suggested_name=figures.suggest_name(
            "compare_signal", *name_parts(slots),
            f"{windows[0].start:%Y-%m-%d}", f"{n_days}d",
        ),
        provenance=lambda: {
            "figure": "compare_signal",
            "inputs": {"slots": slots_record(slots),
                       "starts": [f"{w.start:%Y-%m-%d}" for w in windows],
                       "n_days": int(n_days), "channels": list(channels),
                       "overlays": sorted(overlays), "layout": chosen_layout,
                       "epoch_length_s": recs[0].epoch_length_s},
            "source": source(slots, source_record),
        },
    )


def render_actigram(slots, source_record) -> None:
    """The actigrams on the channel's fixed colour scale, laid out as the box says."""
    recs = [s.rec for s in slots]
    shared = compare_view.shared_channels(recs)
    if not shared.channels:
        st.info("These recordings have no channel in common. " + (shared.note() or ""))
        return
    c1, c2 = st.columns([3, 1])
    with c1:
        channel = st.selectbox("Channel", shared.channels,
                               format_func=lambda c: recording_view.CHANNEL_LABELS.get(c, c),
                               key=f"{_KEY}.compare.actigram_channel")
    with c2:
        log = st.toggle("Log scale", key=f"{_KEY}.compare.actigram_log")
    grams = [actigram_view.actigram(rec, channel, scale=actigram_view.SCALE_FIXED_KIND, log=log)
             for rec in recs]
    chosen_layout = layout()
    fig = mpl.compare_actigram_figure(grams, titles(slots),
                                      per_row=compare_view.LAYOUTS[chosen_layout])
    st.pyplot(fig)
    notes(compare_view.actigram_note(channel, recs[0].epoch_length_s), shared.note(),
           compare_view.devices_differ(recs))

    save_form.render(
        fig, key=f"{_KEY}.save.compare_actigram", tab=figures.TAB_RECORDING,
        participant_id=slots[0].slot.participant_id,
        suggested_name=figures.suggest_name(
            "compare_actigram", *name_parts(slots), channel
        ),
        provenance=lambda: {
            "figure": "compare_actigram",
            "inputs": {"slots": slots_record(slots), "channel": channel,
                       "scale": {"kind": grams[0].scale.kind, "vmin": grams[0].scale.vmin,
                                 "vmax": grams[0].scale.vmax, "log": grams[0].scale.log},
                       "layout": chosen_layout, "epoch_length_s": recs[0].epoch_length_s},
            "source": source(slots, source_record),
        },
    )


def render_coverage(slots, source_record, gap_budgets: tuple[int, ...]) -> None:
    """One coverage timeline per person, each on its own calendar: every session, the slot's dates shaded.

    Coverage shows all of a person's sessions together, so two sessions of one
    person are one timeline (``compare.coverage_slots``).
    """
    drawn = [slots[i] for i in compare_view.coverage_slots([s.slot for s in slots])]
    budget = st.selectbox(
        coverage_view.GAP_LABEL, gap_budgets, index=None,
        placeholder=coverage_view.GAP_PLACEHOLDER,
        format_func=coverage_view.gap_words, key=f"{_KEY}.compare.coverage_budget",
        help=coverage_view.GAP_HELP,
    )
    covs = [coverage_view.coverage(s.person, max_gap_days=budget) for s in drawn]
    fig = mpl.compare_coverage_figure(covs, [s.slot.participant_id for s in drawn],
                                      shown=[s.dates for s in drawn])
    st.pyplot(fig)
    st.caption("Coverage shows every session of each person together, one timeline per person, "
               "each on its own calendar.")

    save_form.render(
        fig, key=f"{_KEY}.save.compare_coverage", tab=figures.TAB_RECORDING,
        participant_id=slots[0].slot.participant_id,
        suggested_name=figures.suggest_name(
            "compare_coverage", *dict.fromkeys(s.slot.participant_id for s in slots),
            None if budget is None else f"budget{budget}",
        ),
        provenance=lambda: {
            "figure": "compare_coverage",
            "inputs": {"slots": slots_record(slots),
                       "timelines": [s.slot.participant_id for s in drawn],
                       "max_gap_days": budget,
                       "epoch_length_s": slots[0].rec.epoch_length_s},
            "source": source(slots, source_record),
        },
    )


#: Said on the sub-tabs that show one recording at a time.
SINGLE_ONLY: str = ("Raw signal and Quality checks show one recording at a time. Switch **Compare** "
                    "off to see them.")


def notes(*sentences: str | None) -> None:
    """Each sentence given, as a caption."""
    for sentence in sentences:
        if sentence:
            st.caption(sentence)
