"""The coverage timeline: a whole recording on one calendar axis.

Three lanes, and only the last one depends on a choice:

- **sessions** -- each session's first and last recorded day; only when the
  recording names its sessions (an All of Us record has none, and one bar
  from first day to last would say nothing the recorded days do not);
- **recorded days** -- every day with at least one epoch, with the share of
  the day's slots that have one (a partial first day shows as partial);
- **coverage blocks** -- only when a gap budget is given. ``max_gap_days``
  decides what a *model* treats as one continuous stretch, and it is a
  value-deciding parameter with no default, so this view
  never picks one: with no budget the lane is absent, and with one it shows
  what classical windowing (budget 1) or the DL path (budget 7) would see.

The page says none of those words: the choice is the Features pane's "longest
gap bridged" (:data:`GAP_LABEL`, from the one map of the window settings'
words, ``features.CONFIG_WORDS``), a block is a *stretch*, and the help says
what a split is for (:data:`GAP_HELP`).
"""

from __future__ import annotations

import dataclasses

import pandas as pd

from riseup.preprocessing.windowing import dense
from riseup.preprocessing.windowing import segments
from riseup.viz.views import features as features_view
from riseup.viz.views import recording as recording_view
from riseup.viz.words import plural

#: The gap choice, in the Features pane's own words: one setting, one name.
GAP_LABEL: str = features_view.CONFIG_WORDS["max_gap_days"][0]

#: The gap choices offered, in days: none bridged, a day, a few, a week, a fortnight.
GAP_CHOICES: tuple[int, ...] = (0, 1, 3, 7, 14)

#: Said in the gap choice before one is made.
GAP_PLACEHOLDER: str = "none: choose one to see where this recording would be split"

#: What the gap choice does, and what a split is for.
GAP_HELP: str = (
    "Recordings have days with no data. Up to this many empty days in a row are bridged: the "
    "recording carries on across them. A longer gap splits it. A split is where a feature "
    "window, or the run of days a model reads, has to stop, so days on either side of a long "
    "absence are never summarised together. Preprocess ▸ Features asks for the same number."
)


def gap_words(max_gap_days: int) -> str:
    """One gap choice in words: ``1`` is ``"1 day"``."""
    return plural(int(max_gap_days), "day")


def stretches_lane(max_gap_days: int) -> str:
    """The name of the lane that shows the stretches a gap choice leaves."""
    if int(max_gap_days) == 0:
        return "Stretches (no empty day bridged)"
    return f"Stretches (gaps up to {gap_words(max_gap_days)} bridged)"


def summary_words(cov: "Coverage") -> str:
    """The figure's one-line summary: recorded days over calendar days, and the sessions if any.

    A recording with no named sessions (All of Us) says nothing about sessions.
    """
    day = pd.Timedelta(days=1)
    span = (cov.days["date"].max() + day - cov.days["date"].min()).days
    n_sessions = int(cov.sessions["session_id"].astype("string").fillna("").ne("").sum())
    parts = [f"{plural(len(cov.days), 'recorded day')} over {plural(span, 'calendar day')}"]
    if n_sessions:
        parts.append(plural(n_sessions, "session"))
    parts.append("shade = share of the day recorded")
    return " · ".join(parts)


@dataclasses.dataclass(frozen=True)
class Coverage:
    """What the coverage timeline draws.

    Attributes
    ----------
    sessions : pandas.DataFrame
        ``session_id``, ``first_date``, ``last_date``. One unnamed row when
        the recording has no sessions.
    days : pandas.DataFrame
        ``date`` and ``share`` (0-1] of slots with an epoch.
    blocks : pandas.DataFrame or None
        ``segments.find_coverage_blocks`` output for ``max_gap_days``; ``None``
        when no budget was given.
    max_gap_days : int or None
    """

    participant_id: str
    epoch_length_s: int
    sessions: pd.DataFrame
    days: pd.DataFrame
    blocks: pd.DataFrame | None
    max_gap_days: int | None
    deployment_regime: str | None

    @property
    def has_sessions(self) -> bool:
        """Whether the recording names its sessions, so the sessions lane says something."""
        return bool(self.sessions["session_id"].astype("string").fillna("").ne("").any())


def coverage(rec: recording_view.Recording, *, max_gap_days: int | None) -> Coverage:
    """The coverage of one recording, with blocks only for a stated budget.

    Parameters
    ----------
    rec : Recording
    max_gap_days : int or None
        Required keyword with no default. ``None`` draws no blocks lane.
    """
    epochs = rec.epochs
    per_day = dense.epochs_per_day(rec.epoch_length_s)
    dates = epochs["timestamp"].dt.normalize()
    days = (
        dates.value_counts().sort_index().rename_axis("date").reset_index(name="n")
        .assign(share=lambda f: (f["n"] / per_day).clip(upper=1.0))
        .drop(columns="n")
    )
    sessions = recording_view.session_spans(rec)[["session_id", "first_date", "last_date"]]

    blocks = None
    if max_gap_days is not None:
        blocks = segments.find_coverage_blocks(
            segments.recorded_days_from_epochs(epochs),
            max_gap_days=max_gap_days,
            deployment_regime=rec.deployment_regime,
        )
    return Coverage(
        participant_id=rec.participant_id,
        epoch_length_s=rec.epoch_length_s,
        sessions=sessions,
        days=days,
        blocks=blocks,
        max_gap_days=max_gap_days,
        deployment_regime=rec.deployment_regime,
    )


__all__ = [
    "Coverage",
    "GAP_CHOICES",
    "GAP_HELP",
    "GAP_LABEL",
    "GAP_PLACEHOLDER",
    "coverage",
    "gap_words",
    "stretches_lane",
    "summary_words",
]
