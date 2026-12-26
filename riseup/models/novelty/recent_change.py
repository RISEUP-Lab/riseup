"""The recent change: one feature's last few days, or weeks, against the same person's usual days, every day.

The per-person detectors (``models.novelty.scorer``) ask whether **today** is unusual for the person. A slow illness may
move a person's days a little for weeks while no single day stands out, so this detector asks another question: have the
**recent** days, taken together, been low (or high) for this person?

**A score a day.** On day D, with the arithmetic of ``models.novelty.change``:

1. **The recent days**: the person's valid days dated D − ``recent_days`` + 1 to D, at least ``min_recent`` of them.
2. **The usual days**: their valid days in the ``usual_days`` that ended ``usual_ends`` days before D, at least
   ``min_usual`` of them. The days between are read by neither, so a change in progress has not entered the usual.
3. **The change** (``compare``, one of :data:`COMPARISONS`):

   - ``places``: each recent day's place among the usual days (the share of them below it, a tie counting half),
     averaged: 0.5 when the recent days sit in the middle of the usual ones, 0 when every one is below them all. It is
     on the same scale for every person and every feature.
   - ``averages``: the recent average less the usual one, in the feature's units. For few usual days, where a place is
     coarse.
4. **The score**, high when the change is in the feature's declared ``direction``: for ``low``, 1 less the average
   place, or the difference with its sign turned; for ``high``, the place or the difference itself.

For example, with ``places``, 28 recent days and a feature read ``low``: if a person's recent days average a place of
0.31 among their usual ones, the score is 0.69.

**Online.** A score on D reads days dated up to D and nothing later. Neither stretch reaches back past the day the
detector last learned afresh (``change.learned_since``): a silence keeps what was learned, a record of the condition
does not.

**When there is a score.** The detector's states are every detector's (``scorer.window_states``): a window is scored
when it is a valid day outside the burn-in, with enough recent and usual days. A dormant window after a record keeps a
score for diagnostics, marked ``frozen``, which no alarm policy reads.

**What a round holds** (:func:`score_person`; the outputs' names are ``models.schema``'s): ``daily.m1``, the score;
``feature.<name>``, the change before its direction (the average place, or the difference); ``domain.<name>``, the score
again, since the rung has one domain of one feature; and the flags ``joined`` (every valid day outside a dormancy:
nothing is held out of the usual), ``frozen`` and ``burn_in``. There is no ``daily.m2`` (one domain) and no ``z`` (the
score is not ranked again in its own history), and a domain score is no quantile, so only the alarm policies of
:data:`POLICIES` can read it.

It fits nothing, on anyone. With the experiment's common-mode term the feature is read less the peers' season, as every
stream model's features are (``models.novelty.rounds.score_people``).
"""

from __future__ import annotations

import dataclasses
import typing as t

import numpy as np
import pandas as pd

from riseup.models.novelty import change
from riseup.models.novelty import scorer as scorer_mod
from riseup.preprocessing.windowing.features import day as day_features

__all__ = [
    "COMPARISONS",
    "Config",
    "MODEL_KEY",
    "POLICIES",
    "SPAN_FIELDS",
    "check_rung",
    "reading",
    "score_person",
]

#: The registry key of the model.
MODEL_KEY: str = "recent_change"
#: How the recent days are compared with the usual ones (module docstring).
COMPARISONS: tuple[str, ...] = ("places", "averages")
#: The parameters that say which days are recent and which are usual (``change.Spans``' fields).
SPAN_FIELDS: tuple[str, ...] = tuple(f.name for f in dataclasses.fields(change.Spans))
#: The alarm policies that read the daily score alone, so the only ones that can read this detector (module docstring)
#: or the population comparator's recent form.
POLICIES: tuple[str, ...] = ("threshold", "k_of_n")
#: Days whose places are computed at a time. Each is compared with the days of its own stretches only, so a block needs
#: the table of its days' stretches and not of the person's whole record; the answers are the same.
_BLOCK_DAYS: int = 512


@dataclasses.dataclass(frozen=True)
class Config:
    """What one detector is: its days, its comparison, its one feature and the task's states.

    Attributes
    ----------
    spans : change.Spans
        Which days are recent and which are usual.
    compare : str
        One of :data:`COMPARISONS`.
    domain, feature : str
        The rung's one domain and its one feature.
    direction : str
        ``low`` or ``high``: which way the feature moves when the score rises.
    min_history_days, reset_after_days : int
        The task's burn-in and silence days, which set the states (``scorer.window_states``).
    """

    spans: change.Spans
    compare: str
    domain: str
    feature: str
    direction: str
    min_history_days: int
    reset_after_days: int

    def __post_init__(self) -> None:
        if self.compare not in COMPARISONS:
            raise ValueError(f"{MODEL_KEY}: compare is one of {list(COMPARISONS)}, got {self.compare!r}")
        if self.feature not in day_features.ALL_FEATURES or self.feature in day_features.CIRCULAR:
            raise ValueError(f"{MODEL_KEY}: it reads one feature with a low and a high end, got {self.feature!r}")
        if self.direction not in scorer_mod.DIRECTIONS:
            raise ValueError(f"{MODEL_KEY}: the feature's direction is one of {list(scorer_mod.DIRECTIONS)}, got "
                             f"{self.direction!r}")

    @property
    def features(self) -> tuple[str, ...]:
        """The features scored: the one."""
        return (self.feature,)


def check_rung(name: str, domains: t.Sequence[tuple[str, t.Sequence[str]]], direction: t.Mapping[str, str], *,
               model: str = MODEL_KEY) -> None:
    """What a rung that reads many days together must be, a ``recent_change`` one or a population comparator given
    ``recent_days`` (``model`` names which): one domain of one feature, not circular, which the experiment's
    ``direction`` reads ``low`` or ``high`` (without one, no change is the bad one).

    Raises
    ------
    ValueError
    """
    named = [f for _, features in domains for f in features]
    if len(domains) != 1 or len(named) != 1:
        raise ValueError(f"rung {name!r}: {model} reads one feature, in one domain, got "
                         f"{ {d: list(fs) for d, fs in domains} }")
    if named[0] in day_features.CIRCULAR:
        raise ValueError(f"rung {name!r}: {model} reads whether days are low or high, and {named[0]!r} is a time "
                         "of day, which has no low and high end")
    if named[0] not in direction:
        raise ValueError(f"rung {name!r}: {model} reads {named[0]!r} in one direction, and the experiment's "
                         "direction names none for it: \"low\" or \"high\"")


def reading(values: np.ndarray, valid: np.ndarray, since: np.ndarray, spans: change.Spans, compare: str,
            at: np.ndarray) -> np.ndarray:
    """``(len(at),)`` float64: the change on the days ``at`` of one person's consecutive days, before its direction
    (module docstring): the recent days' average place among the usual ones (``places``), or their average less the
    usual average (``averages``). NaN on a day without enough of either. The other parameters are ``change.gap``'s."""
    at = np.asarray(at, dtype="int64")
    if compare == "averages":
        return change.change(change.gap(values, valid, since, spans), relative=False)[at]
    if not len(at):
        return np.zeros(0)
    return 0.5 + np.concatenate([change.rank_change(values, valid, since, spans, at[k:k + _BLOCK_DAYS])
                                 for k in range(0, len(at), _BLOCK_DAYS)])


def score_person(days, features: pd.DataFrame, events: scorer_mod.PersonEvents,
                 config: Config) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One person's scores (module docstring): the ``scores`` and ``feature_scores`` rows, as ``scorer.score_person``
    writes them.

    Parameters
    ----------
    days : windowing.stream.StreamDays
        The person's windows, one a calendar day with none missing (``windowing.stream.stream_windows``).
    features : pandas.DataFrame
        Their day features, one row per window, holding ``config.feature``.
    events : scorer.PersonEvents
        Their knowledge dates.
    config : Config

    Raises
    ------
    ValueError
        Windows that are not consecutive days: the stretches are counted in calendar days.
    """
    n = len(days)
    numbers = days.dates.values.astype("datetime64[D]").astype("int64") if n else np.zeros(0, dtype="int64")
    if n and (np.diff(numbers) != 1).any():
        raise ValueError(f"{MODEL_KEY}: the person's windows are not consecutive days, and the recent and usual days are "
                         "counted in calendar days")
    valid = np.asarray(days.scored, dtype=bool) if n else np.zeros(0, dtype=bool)
    states = scorer_mod.window_states(numbers, valid, events, min_history_days=config.min_history_days,
                                      silence_days=config.reset_after_days)
    values = features[config.feature].to_numpy(dtype="float64") if n else np.zeros(0)
    scored = np.flatnonzero(valid & ~states.burn_in)
    found = np.full(n, np.nan)
    found[scored] = reading(values, valid, change.learned_since(states), config.spans, config.compare, scored)
    if config.direction == "high":
        score = found
    else:
        score = 1.0 - found if config.compare == "places" else -found
    nothing = np.full(n, np.nan)
    m = len(scorer_mod.TOP_M)
    daily = np.column_stack([score if k == 0 else nothing for k in range(m)])
    return scorer_mod._tables(days, processed=valid, joined=valid & ~states.dormant, frozen=states.dormant,
                              burn_in=states.burn_in, daily=daily, z=np.full((n, m), np.nan), q=found[:, None],
                              dom_dir=score[:, None], member_q=np.zeros((1, n, 1)), names=[config.feature],
                              domain_names=[config.domain], members=[(MODEL_KEY, MODEL_KEY)])
