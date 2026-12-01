"""A few days of one participant's canonical channels, with what overlays them.

The canonical half of the "isolated view": one
panel per channel on one time axis, plus the strips that say how to read them
-- wear, sleep, labels, day validity. The raw half, which reads a device's own
files, is :mod:`riseup.viz.views.raw`.

**A gap is never drawn joined.** The epoch table is sparse -- an epoch the
source never reported has no row -- so every channel is re-indexed onto the
full epoch grid of the window, and a missing epoch is ``NaN``, which breaks
the line. ``wear`` distinguishes four things on that grid: worn, not worn, not
known (the source could not tell), and no epoch at all.

Nothing here computes a statistic, so ``mad`` is drawn as it is: the rule
against aggregating it is about summaries, not about plotting each epoch's own
value.

**Sessions are marked, never assumed away.** A recording is read whole, every
session included, so a window may cross from one session into the next; the
window carries each session's extent, and the figure draws the boundary. A
window can also be confined to one session (:func:`window_starts`), which is
how a user finds the days that hold data on a recording whose deployments are
months apart.

**An overlay is offered only where the recording has something for it**
(:func:`available_overlays`), so a switch never does nothing; and one the
recording has but this window does not is named (:func:`overlays_absent_from`)
rather than silently left out.
"""

from __future__ import annotations

import dataclasses
import typing as t

import pandas as pd

from riseup.viz.views import recording as recording_view
from riseup.viz.views.recording import NO_EPOCH, NOT_WORN, WEAR_UNKNOWN, WORN

#: Window lengths offered, in days.
WINDOW_DAYS: tuple[int, ...] = (1, 3, 7, 14)

#: The most channels drawn at once. Past four, panels get too short to read.
MAX_PANELS: int = 4

#: The switchable overlays, in the order they are offered and drawn. Wear is
#: not among them: it is always drawn.
OVERLAY_SLEEP = "Sleep windows"
OVERLAY_STAGES = "Sleep stages"
OVERLAY_LABELS = "Labels"
OVERLAY_VALID_DAYS = "Valid days"
OVERLAYS: tuple[str, ...] = (OVERLAY_SLEEP, OVERLAY_STAGES, OVERLAY_LABELS, OVERLAY_VALID_DAYS)


@dataclasses.dataclass(frozen=True)
class Panel:
    """One channel over the window, on the full epoch grid (``NaN`` = no value)."""

    channel: str
    label: str
    values: pd.Series


@dataclasses.dataclass(frozen=True)
class SignalWindow:
    """What the Signal view draws.

    Attributes
    ----------
    participant_id : str
    epoch_length_s : int
    start, end : pandas.Timestamp
        Half-open window, midnight to midnight.
    grid : pandas.DatetimeIndex
        Every epoch start in the window.
    panels : list of Panel
    wear : pandas.Series
        On ``grid``: :data:`WORN`, :data:`NOT_WORN`, :data:`WEAR_UNKNOWN` or
        :data:`NO_EPOCH`.
    stages : pandas.Series
        On ``grid``: the epoch's ``sleep_stage``, ``<NA>`` where unstaged or
        absent. All-``<NA>`` for a source with no stager.
    sleep_episodes : pandas.DataFrame
        ``onset``, ``wake``, ``night_qc_pass`` for episodes overlapping the
        window, from ``intervals``.
    labels : pandas.DataFrame
        ``start``, ``end`` (exclusive, midnight) and ``state`` for label runs
        overlapping the window.
    label_states : tuple of str
        The cohort's vocabulary, for stable colours.
    valid_days : pandas.DataFrame
        ``date`` and ``is_valid_day`` for the window's days that have a
        ``daily`` row.
    sessions : pandas.DataFrame
        ``session_id``, ``start``, ``end`` for the sessions overlapping the
        window. Empty unless the recording has at least two named sessions:
        with one, or none (AoU), there is no boundary to show.
    session_boundaries : tuple of pandas.Timestamp
        Where one session ends or the next begins, inside the window. The
        start of the first session and the end of the last are the edges of
        the recording, not boundaries, and are not listed.
    """

    participant_id: str
    epoch_length_s: int
    start: pd.Timestamp
    end: pd.Timestamp
    grid: pd.DatetimeIndex
    panels: list[Panel]
    wear: pd.Series
    stages: pd.Series
    sleep_episodes: pd.DataFrame
    labels: pd.DataFrame
    label_states: tuple[str, ...]
    valid_days: pd.DataFrame
    sessions: pd.DataFrame
    session_boundaries: tuple[pd.Timestamp, ...]

    @property
    def has_stages(self) -> bool:
        return bool(self.stages.notna().any())


def available_overlays(rec: recording_view.Recording) -> tuple[str, ...]:
    """The overlays this recording has anything for, in :data:`OVERLAYS` order.

    An overlay the recording cannot fill -- labels on a dataset that has none,
    stages from a source with no stager -- is not offered at all, rather than
    offered as a switch that does nothing.
    """
    intervals = rec.intervals
    has = {
        OVERLAY_SLEEP: len(intervals) > 0
        and {"sleep_onset", "wake_time"} <= set(intervals.columns)
        and bool((intervals["sleep_onset"].notna() & intervals["wake_time"].notna()).any()),
        OVERLAY_STAGES: "sleep_stage" in rec.epochs.columns
        and bool(rec.epochs["sleep_stage"].notna().any()),
        OVERLAY_LABELS: len(rec.labels) > 0,
        OVERLAY_VALID_DAYS: len(rec.daily) > 0,
    }
    return tuple(o for o in OVERLAYS if has[o])


def overlays_absent_from(window: "SignalWindow", selected: t.Iterable[str]) -> tuple[str, ...]:
    """Of the ``selected`` overlays, those with nothing inside this window."""
    empty = {
        OVERLAY_SLEEP: window.sleep_episodes.empty,
        OVERLAY_STAGES: not window.has_stages,
        OVERLAY_LABELS: window.labels.empty,
        OVERLAY_VALID_DAYS: window.valid_days.empty,
    }
    chosen = set(selected)
    return tuple(o for o in OVERLAYS if o in chosen and empty[o])


#: The channels that say how active a person was, in the order one is chosen
#: to open on: movement where the device measures it, else steps.
ACTIVITY_CHANNELS: tuple[str, ...] = ("enmo", "steps")

#: Shown beside the activity channel when the person has it.
COMPANION_CHANNEL: str = "hr_avg"


def default_channels(rec: recording_view.Recording) -> tuple[str, ...]:
    """What Signal opens on: the activity channel, with pulse rate where the person has it.

    Movement (or steps, on a device that counts them instead) plus pulse rate
    on an E4 or a Fitbit; movement alone on an Axivity, whose temperature is the
    device's own rather than the body's. A person with no activity channel opens
    on their first channel alone, and one with no channel on nothing.
    """
    activity = next((c for c in ACTIVITY_CHANNELS if c in rec.channels), None)
    if activity is None:
        return rec.channels[:1]
    return (activity,) + ((COMPANION_CHANNEL,) if COMPANION_CHANNEL in rec.channels else ())


def signal_window(
    rec: recording_view.Recording,
    channels: t.Sequence[str],
    *,
    start: pd.Timestamp,
    n_days: int,
) -> SignalWindow:
    """Cut a window of ``n_days`` days starting at ``start`` out of a recording.

    Raises
    ------
    ValueError
        No channel, more than :data:`MAX_PANELS`, a channel with no values for
        this person, or a window length outside :data:`WINDOW_DAYS`.
    """
    channels = list(dict.fromkeys(channels))
    if not channels:
        raise ValueError("Choose at least one channel.")
    if len(channels) > MAX_PANELS:
        raise ValueError(f"At most {MAX_PANELS} channels can be drawn at once.")
    missing = [c for c in channels if c not in rec.channels]
    if missing:
        raise ValueError(
            f"{', '.join(missing)} has no values for {rec.participant_id}, so there is "
            "nothing to draw."
        )
    if n_days not in WINDOW_DAYS:
        raise ValueError(f"n_days must be one of {WINDOW_DAYS}, got {n_days}.")

    start = pd.Timestamp(start).normalize()
    end = start + pd.Timedelta(days=n_days)
    grid = pd.date_range(
        start, end, freq=pd.Timedelta(rec.epoch_length_s, unit="s"), inclusive="left"
    )
    epochs = rec.epochs
    inside = epochs[(epochs["timestamp"] >= start) & (epochs["timestamp"] < end)]
    by_time = inside.set_index("timestamp")

    panels = [
        Panel(
            channel=c,
            label=recording_view.channel_label(c, rec.devices),
            values=by_time[c].astype("float64").reindex(grid),
        )
        for c in channels
    ]

    present = pd.Series(grid.isin(by_time.index), index=grid)
    flag = by_time["wear_flag"].reindex(grid)
    wear = pd.Series(NO_EPOCH, index=grid, dtype="int8")
    wear[present & flag.isna()] = WEAR_UNKNOWN
    wear[present & (flag == True)] = WORN  # noqa: E712 -- nullable boolean
    wear[present & (flag == False)] = NOT_WORN  # noqa: E712

    stages = (
        by_time["sleep_stage"].reindex(grid).astype("string")
        if "sleep_stage" in by_time.columns
        else pd.Series(pd.NA, index=grid, dtype="string")
    )

    episodes = rec.intervals
    if len(episodes) and {"sleep_onset", "wake_time"} <= set(episodes.columns):
        overlap = episodes[(episodes["wake_time"] > start) & (episodes["sleep_onset"] < end)]
        sleep = pd.DataFrame(
            {
                "onset": overlap["sleep_onset"].to_numpy(),
                "wake": overlap["wake_time"].to_numpy(),
                "night_qc_pass": overlap["night_qc_pass"].to_numpy()
                if "night_qc_pass" in overlap
                else pd.NA,
            }
        )
    else:
        sleep = pd.DataFrame(columns=["onset", "wake", "night_qc_pass"])

    labels = rec.labels
    labels = labels[(labels["end"] >= start) & (labels["start"] < end)].assign(
        end=lambda f: f["end"] + pd.Timedelta(days=1)
    )

    daily = rec.daily
    if len(daily):
        dates = pd.to_datetime(daily["date"])
        valid = daily[(dates >= start) & (dates < end)]
        valid_days = pd.DataFrame(
            {"date": pd.to_datetime(valid["date"]).to_numpy(),
             "is_valid_day": valid["is_valid_day"].to_numpy()}
        )
    else:
        valid_days = pd.DataFrame(columns=["date", "is_valid_day"])

    spans = recording_view.session_spans(rec)
    if (spans["session_id"] != "").sum() >= 2:
        edges = [*spans["end"].iloc[:-1], *spans["start"].iloc[1:]]
        boundaries = tuple(sorted({pd.Timestamp(b) for b in edges if start < b < end}))
        spans = spans[(spans["end"] > start) & (spans["start"] < end)]
    else:
        boundaries = ()
        spans = spans.iloc[0:0]

    return SignalWindow(
        participant_id=rec.participant_id,
        epoch_length_s=rec.epoch_length_s,
        start=start,
        end=end,
        grid=grid,
        panels=panels,
        wear=wear,
        stages=stages,
        sleep_episodes=sleep.reset_index(drop=True),
        labels=labels.reset_index(drop=True),
        label_states=rec.label_states,
        valid_days=valid_days,
        sessions=spans[["session_id", "start", "end"]].reset_index(drop=True),
        session_boundaries=boundaries,
    )


def window_starts(
    rec: recording_view.Recording, session: str | None = None
) -> tuple[pd.Timestamp, pd.Timestamp]:
    """The earliest and latest day a window may start on.

    Parameters
    ----------
    rec : Recording
    session : str, optional
        Confine the window to one of :func:`recording.named_sessions`. ``None``
        allows the whole recording.

    Raises
    ------
    ValueError
        ``session`` is not one of this recording's sessions.
    """
    if session is None:
        return rec.first_date, rec.last_date
    spans = recording_view.session_spans(rec)
    match = spans[spans["session_id"] == session]
    if match.empty or not session:
        raise ValueError(f"{rec.participant_id} has no session {session!r}.")
    return match["first_date"].iloc[0], match["last_date"].iloc[0]


__all__ = [
    "MAX_PANELS",
    "NOT_WORN",
    "NO_EPOCH",
    "OVERLAYS",
    "OVERLAY_LABELS",
    "OVERLAY_SLEEP",
    "OVERLAY_STAGES",
    "OVERLAY_VALID_DAYS",
    "Panel",
    "SignalWindow",
    "WEAR_UNKNOWN",
    "WINDOW_DAYS",
    "WORN",
    "available_overlays",
    "ACTIVITY_CHANNELS",
    "COMPANION_CHANNEL",
    "default_channels",
    "overlays_absent_from",
    "signal_window",
    "window_starts",
]
