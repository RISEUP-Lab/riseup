"""Two to four recordings together: what they can be compared on, and on what scale.

Comparing sets people -- or sessions of
one person -- beside each other, **each on their own time axis** (people are
recorded on different dates, and one shared axis would demand an alignment no
reader should have to choose) and **on a shared value axis**, so a higher line
is a higher value and a darker cell a larger one:

- Signal panels of one channel share one value range across every slot: the
  minimum and maximum of what is on screen, so nothing drawn is ever clipped
  (:func:`value_limits`).
- The actigram uses the channel's **fixed** colour scale for every slot
  (``actigram.FIXED_SCALES``), never each person's own percentile, which would
  draw a quiet person as active as a restless one.
- Only the channels every slot has are offered (:func:`shared_channels`), and
  who lacks which is said rather than left as an empty panel.
- Where the slots' devices differ -- two Fitbit models on AoU -- the page says
  so (:func:`devices_differ`): a channel's meaning travels with ``source``.
- **A slot of a person with two or more sessions is always one session**,
  never the whole recording: sessions weeks apart drawn as one stretch of dates
  would show the first and hide the rest. A person with no sessions (All of
  Us) or one is their whole recording (``session`` ``None``), so they can be in
  a comparison once.
- **No recording is compared with itself.** Two slots of one person
  :func:`overlap` when they name the same session, or when either is the whole
  recording. :func:`session_options` and :func:`people_options` offer a slot
  only what overlaps no other slot, and :func:`resolve_slots` moves a slot that
  came to overlap an earlier one (the main participant changed underneath it).
- A comparison holds :data:`MAX_SLOTS`; a person with more sessions is told so
  (:func:`too_many_sessions_note`) and picks which, and
  :func:`sessions_to_add` fills the free slots with the sessions not yet shown.
- Sleep measures and window features share one value range per measure across
  the slots (:func:`measure_limits`, :func:`feature_limits`), and the sleep
  diaries one clock range (:func:`diary_hours`).
"""

from __future__ import annotations

import dataclasses
import typing as t

import numpy as np

from riseup.viz.views import recording as recording_view
from riseup.viz.views import signals as signals_view

if t.TYPE_CHECKING:
    from riseup.viz.views import features as features_view
    from riseup.viz.views import sleep as sleep_view

#: The most slots a comparison holds, for legibility.
MAX_SLOTS: int = 4

#: Each slot's mark, by its place in the comparison: the first, chosen above, is ①, and every other is
#: labelled the same way, so the page never names one "Person 2".
SLOT_MARKS: tuple[str, ...] = ("①", "②", "③", "④")


@dataclasses.dataclass(frozen=True)
class Slot:
    """One side of a comparison: a participant, and optionally one of their sessions."""

    participant_id: str
    session: str | None = None

    def label(self) -> str:
        return self.participant_id + (f" · {self.session}" if self.session else "")


def overlap(a: Slot, b: Slot) -> bool:
    """Whether two slots show some of the same recording.

    They do when they are one person and name the same session, or when either
    is the whole recording (``session`` ``None``), which holds every session.
    """
    return a.participant_id == b.participant_id and (
        a.session is None or b.session is None or a.session == b.session
    )


def check_slots(slots: t.Sequence[Slot]) -> None:
    """Refuse fewer than two slots, more than :data:`MAX_SLOTS`, or two that :func:`overlap`.

    Raises
    ------
    ValueError
    """
    if len(slots) < 2:
        raise ValueError("A comparison needs at least two people or sessions.")
    if len(slots) > MAX_SLOTS:
        raise ValueError(f"A comparison holds at most {MAX_SLOTS} people or sessions.")
    for i, slot in enumerate(slots):
        for earlier in slots[:i]:
            if slot == earlier:
                raise ValueError(f"{slot.label()} is in the comparison twice.")
            if overlap(slot, earlier):
                part = slot if slot.session else earlier
                raise ValueError(f"{part.label()} is in the comparison twice: "
                                 f"{part.participant_id}'s whole recording holds it.")


def _choosable(sessions: t.Sequence[str]) -> tuple[str, ...]:
    # One session is the whole recording: there is nothing to choose.
    return tuple(sessions) if len(sessions) >= 2 else ()


def session_options(
    participant_id: str, sessions: t.Sequence[str], others: t.Sequence[Slot]
) -> tuple[str | None, ...]:
    """What a slot of this person may show beside ``others``, in order.

    Each session, or, for a person with fewer than two, the whole recording
    (``None``); those that :func:`overlap` another slot are left out.

    Parameters
    ----------
    participant_id : str
    sessions : sequence of str
        The person's ``recording.named_sessions``. With fewer than two, the
        whole recording is the only option.
    others : sequence of Slot
        Every other slot of the comparison.
    """
    candidates = _choosable(sessions) or (None,)
    return tuple(s for s in candidates
                 if not any(overlap(Slot(participant_id, s), o) for o in others))


def people_options(
    participants: t.Sequence[str],
    sessions_of: t.Mapping[str, t.Sequence[str]],
    others: t.Sequence[Slot],
) -> tuple[str, ...]:
    """The people a slot may show beside ``others``: everyone with something left to show.

    ``sessions_of`` is needed only for the people already in ``others``; anyone
    else is free, with their whole recording.
    """
    taken = {o.participant_id for o in others}
    return tuple(p for p in participants
                 if p not in taken or session_options(p, sessions_of.get(p, ()), others))


def resolve_slots(
    wanted: t.Sequence[Slot],
    sessions_of: t.Mapping[str, t.Sequence[str]],
    participants: t.Sequence[str],
    *,
    keep_people: bool = False,
) -> list[Slot]:
    """The slots as wanted, each moved off any earlier slot it would overlap.

    The first slot is the main participant and keeps its person. A slot naming
    no session, or one its person does not have, takes the person's first
    session that no other slot names (their whole recording when they have
    fewer than two sessions). A slot that overlaps an earlier one moves to the
    first session of the same person that overlaps no other slot (else no
    earlier one), and failing that, unless ``keep_people``, to the first person
    in no slot. A slot with nowhere to go is kept as wanted, for
    :func:`check_slots` to refuse with its reason.

    Parameters
    ----------
    wanted : sequence of Slot
        The main participant first.
    sessions_of : mapping
        Each slot person's ``recording.named_sessions``.
    participants : sequence of str
        Everyone who may be compared, in the order they are offered.
    keep_people : bool
        Never change a slot's person: a typed id is the user's own words.
    """
    out: list[Slot] = []
    for i, slot in enumerate(wanted):
        pid = slot.participant_id
        named = _choosable(sessions_of.get(pid, ()))
        if slot.session not in named:
            if named:
                # One session, never the whole recording: the first nobody else names.
                named_elsewhere = {o.session for j, o in enumerate(wanted)
                                   if j != i and o.participant_id == pid}
                slot = Slot(pid, next((s for s in named if s not in named_elsewhere), named[0]))
            else:
                slot = Slot(pid)
        if i == 0 or not any(overlap(slot, o) for o in out):
            out.append(slot)
            continue
        later = list(wanted[i + 1:])
        free = (session_options(pid, named, [*out, *later])
                or session_options(pid, named, out))
        if free:
            slot = Slot(pid, free[0])
        elif not keep_people:
            in_slots = {o.participant_id for o in [*out, *later]}
            earlier = {o.participant_id for o in out}
            person = (next((p for p in participants if p not in in_slots), None)
                      or next((p for p in participants if p not in earlier), None))
            if person is not None:
                slot = Slot(person)
        out.append(slot)
    return out


def sessions_to_add(
    participant_id: str, sessions: t.Sequence[str], slots: t.Sequence[Slot]
) -> tuple[str, ...]:
    """The person's sessions no slot shows yet, as many as the free slots hold, in recorded order.

    Parameters
    ----------
    participant_id : str
    sessions : sequence of str
        The person's ``recording.named_sessions``.
    slots : sequence of Slot
        Every slot of the comparison, the main participant's first.
    """
    free = MAX_SLOTS - len(slots)
    if free <= 0:
        return ()
    left = session_options(participant_id, sessions, slots)
    return tuple(s for s in left if s is not None)[:free]


def too_many_sessions_note(n_sessions: int) -> str | None:
    """Said when a person has more sessions than a comparison holds; ``None`` otherwise."""
    if n_sessions <= MAX_SLOTS:
        return None
    return f"Compare shows up to {MAX_SLOTS} sessions at once: pick which {MAX_SLOTS}."


def coverage_slots(slots: t.Sequence[Slot]) -> list[int]:
    """Which slots a coverage comparison draws: the first of each person, in order.

    Coverage shows every session of a person together, so two sessions of one
    person are one timeline, not two.
    """
    seen: set[str] = set()
    out = []
    for i, slot in enumerate(slots):
        if slot.participant_id not in seen:
            seen.add(slot.participant_id)
            out.append(i)
    return out


#: How a comparison's figures (Signal, Actigram, Sleep, Features) are laid out,
#: and how many slots each row holds: one above the other (the default: a time
#: series needs the width) or two to a row. Coverage timelines are always one
#: above the other.
LAYOUT_STACKED: str = "stacked"
LAYOUT_SIDE_BY_SIDE: str = "side_by_side"
LAYOUTS: dict[str, int] = {LAYOUT_STACKED: 1, LAYOUT_SIDE_BY_SIDE: 2}
LAYOUT_LABELS: dict[str, str] = {
    LAYOUT_STACKED: "One above the other",
    LAYOUT_SIDE_BY_SIDE: "Side by side",
}


@dataclasses.dataclass(frozen=True)
class SharedChannels:
    """The channels every slot has, and, for each one left out, who lacks it."""

    channels: tuple[str, ...]
    missing: dict[str, tuple[str, ...]]

    def note(self) -> str | None:
        """Why a channel is not offered, in one sentence per channel; ``None`` if none is."""
        if not self.missing:
            return None
        parts = []
        for channel, who in self.missing.items():
            name = recording_view.CHANNEL_LABELS.get(channel, channel)
            has = "has" if len(who) == 1 else "have"
            parts.append(f"{name} is not offered: {', '.join(who)} {has} no values for it.")
        return " ".join(parts)


def shared_channels(recs: t.Sequence[recording_view.Recording]) -> SharedChannels:
    """The channels with values in every recording, in ``recording.CHANNEL_ORDER``."""
    union = [c for c in recording_view.CHANNEL_ORDER if any(c in r.channels for r in recs)]
    shared = tuple(c for c in union if all(c in r.channels for r in recs))
    missing = {
        c: tuple(dict.fromkeys(r.participant_id for r in recs if c not in r.channels))
        for c in union if c not in shared
    }
    return SharedChannels(shared, missing)


def _limits(values: t.Mapping[str, t.Sequence[np.ndarray]]) -> dict[str, tuple[float, float]]:
    """One range per key: the extent of its finite values, with a small margin; no entry for none."""
    out: dict[str, tuple[float, float]] = {}
    for key, arrays in values.items():
        joined = np.concatenate([np.asarray(a, dtype=float).ravel() for a in arrays]) if arrays \
            else np.array([])
        joined = joined[np.isfinite(joined)]
        if not joined.size:
            continue
        lo, hi = float(joined.min()), float(joined.max())
        pad = (hi - lo) * 0.05 or max(abs(hi) * 0.05, 1e-9)
        out[key] = (lo - pad, hi + pad)
    return out


def value_limits(
    windows: t.Sequence[signals_view.SignalWindow],
) -> dict[str, tuple[float, float]]:
    """One value range per channel across every slot's window: the extent of what is drawn.

    A small margin keeps the extreme points off the frame. A channel with no
    value in any window has no entry, and its panels keep their own axis.
    """
    values: dict[str, list[np.ndarray]] = {}
    for window in windows:
        for panel in window.panels:
            values.setdefault(panel.channel, []).append(panel.values.to_numpy(dtype=float))
    return _limits(values)


def measure_limits(
    series: t.Sequence[t.Sequence["sleep_view.MeasureSeries"]], *, recomputed: bool,
) -> dict[str, tuple[float, float]]:
    """One value range per sleep measure across every slot's nights, as :func:`value_limits`.

    ``series`` holds each slot's ``sleep.measure_series``; with ``recomputed``
    the values recomputed from the sleep stages are drawn too, so they count.
    """
    values: dict[str, list[np.ndarray]] = {}
    for slot in series:
        for s in slot:
            values.setdefault(s.key, []).append(np.asarray(s.values, dtype=float))
            if recomputed and s.epoch_values is not None:
                values[s.key].append(np.asarray(s.epoch_values, dtype=float))
    return _limits(values)


def feature_limits(
    panels: t.Sequence[t.Sequence["features_view.FeaturePanel"]],
) -> dict[str, tuple[float, float]]:
    """One value range per window feature across every slot, as :func:`value_limits`.

    A clock-time feature has no entry: its axis is always the whole day, 00:00 to 24:00.
    """
    values: dict[str, list[np.ndarray]] = {}
    for slot in panels:
        for panel in slot:
            if not panel.clock:
                values.setdefault(panel.feature, []).append(np.asarray(panel.values, dtype=float))
    return _limits(values)


def diary_hours(views: t.Sequence["sleep_view.Sleep"]) -> tuple[float, float]:
    """One clock range for every slot's sleep diary: the widest of their own (``Sleep.axis_hours``)."""
    return (min(v.axis_hours[0] for v in views), max(v.axis_hours[1] for v in views))


@dataclasses.dataclass(frozen=True)
class SharedItems:
    """The measures (or features) every slot offers, and, for each one left out, which slots lack it."""

    items: tuple[str, ...]
    missing: dict[str, tuple[str, ...]]

    def note(self, label: t.Callable[[str], str]) -> str | None:
        """Why an item is not offered, in one sentence per item; ``None`` if every one is."""
        if not self.missing:
            return None
        parts = []
        for item, who in self.missing.items():
            has = "has" if len(who) == 1 else "have"
            parts.append(f"{label(item)} is not offered: {', '.join(who)} {has} no values for it.")
        return " ".join(parts)


def shared_items(offered: t.Sequence[t.Sequence[str]], who: t.Sequence[str]) -> SharedItems:
    """What every slot offers, in the first offering order; ``who`` names each slot."""
    union = list(dict.fromkeys(i for o in offered for i in o))
    shared = tuple(i for i in union if all(i in o for o in offered))
    missing = {i: tuple(dict.fromkeys(w for w, o in zip(who, offered) if i not in o))
               for i in union if i not in shared}
    return SharedItems(shared, missing)


def devices_differ(recs: t.Sequence[recording_view.Recording]) -> str | None:
    """A sentence when the slots' recordings come from different devices, else ``None``."""
    devices = sorted({d for r in recs for d in r.devices})
    if len(devices) < 2:
        return None
    return (f"These recordings come from different devices ({', '.join(devices)}); values from "
            "different devices may not be directly comparable.")


#: Said under a Sleep or Features comparison.
MEASURES_NOTE: str = (
    "Each person keeps their own dates. A measure's value axis is the same in every panel, so a "
    "higher point is a higher value."
)

#: Said under a Signal comparison.
SIGNAL_NOTE: str = (
    "Each person keeps their own dates. The value axis is the same in every panel of a channel, "
    "so a higher line is a higher value."
)


def actigram_note(channel: str, epoch_length_s: int) -> str:
    """Why the colour scale cannot be chosen in a comparison, with the scale used."""
    from riseup.viz.views import actigram as actigram_view

    lo, hi = actigram_view.fixed_scale(channel, epoch_length_s)
    unit = recording_view.CHANNEL_UNITS.get(channel, "")
    return (f"In a comparison the colour scale is the same fixed one for everyone ({lo:g}–{hi:g}"
            f"{' ' + unit if unit else ''}), so a quiet person is not drawn as active as a "
            "restless one.")


__all__ = [
    "LAYOUTS",
    "LAYOUT_LABELS",
    "LAYOUT_SIDE_BY_SIDE",
    "LAYOUT_STACKED",
    "MAX_SLOTS",
    "MEASURES_NOTE",
    "SIGNAL_NOTE",
    "SLOT_MARKS",
    "SharedChannels",
    "SharedItems",
    "Slot",
    "actigram_note",
    "check_slots",
    "coverage_slots",
    "devices_differ",
    "diary_hours",
    "feature_limits",
    "measure_limits",
    "overlap",
    "people_options",
    "resolve_slots",
    "session_options",
    "sessions_to_add",
    "shared_channels",
    "shared_items",
    "too_many_sessions_note",
    "value_limits",
]
