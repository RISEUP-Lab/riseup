"""The per-person online scorer: one person's days, scored one at a time.

A **detector** learns a person's own normal from their past days and scores each new day by how
unusual it is. It reads a person's streamed days (``preprocessing.windowing.stream``) and their
features (``windowing/features/day.py``) and the knowledge dates of their condition's episodes (the
events labellings), and nothing else: no label, no other person. It is **online**: the state it
scores day D with is built from windows dated before D, and the one decision it takes on D -- whether
D joins what it learns from -- reads D's own scores, never a later day.

**The states** (:func:`window_states`, the one definition, which the population comparator reads too). On each
eligible window (a noon valid day, ``StreamDays.scored``) a detector is in one of three states, set by the valid days
and the person's knowledge dates alone, never by what the detector computes, so they are the same for every detector:

- **dormant** from a ``known`` event (a record of the condition) to the day before the ``over`` that leaves no episode
  open (:func:`frozen_intervals`). The other dormancy, a **silence** (``reset_after_days`` or more days in a row with
  no valid day), holds no eligible window, so it shows only as the restart on the first valid day after it;
- **burn-in**: the first ``min_history_days`` valid days after the detector starts, or restarts after a dormancy.
  Window D counts the non-dormant valid days of its burn-in dated up to D − :data:`BURN_IN_LAG_DAYS` (D − 1): a noon
  window's validity is known when it ends, at noon on its date, so every day counted is known when window D opens;
- **ready** otherwise: from the day after the burn-in's last valid day.

With ``min_history_days`` the labels' burn-in and ``reset_after_days`` the labels' silence days, an eligible window is
ready exactly when the labels' detector states are ready on its date. A detector scores, joins and can raise an alarm
only when ready.

The life of a detector, window by window (each window an eligible one):

1. **The burn-in**. While fewer than half of its days are known a window is a **fit** day: it joins the reference with
   no residual. Then each window is a **seed** day: forecast from the reference so far, its residual recorded out of
   sample, and it joins unconditionally. When the burn-in completes, each seed day's scores are computed against the
   burn-in's other seed days (leave-one-out), which seeds the histories the later scores are ranked in. A burn-in
   window has no score.
2. **Scoring**, every ready window: per forecaster (:mod:`.forecasters`) and feature, the
   **forecast** from the reference days and the residual; the **feature score** *q*, the residual's
   mid-rank quantile among the residual history, ``(#{r < r_t} + ½ #{r = r_t} + ½) / (n + 1)``; for an
   ensemble the mean of its ready members' *q*. Each feature's **unusualness** in its direction
   (two-sided ``|2q − 1|``, ``low`` ``max(0, 1 − 2q)``, ``high`` ``max(0, 2q − 1)``); each domain's
   raw score the mean over its present features, **re-ranked** within the domain's own history by
   the same mid-rank formula (two-sided for the gate, directional for the daily score); the **daily
   score** for *M* = 1, 2, the mean of the top *M* directional domain scores (none with fewer than
   *M* domains present), and its ``z``, Φ⁻¹ of the daily score re-ranked within its own history.
3. **The update gate**: the day joins the reference unless it is unusual. ``vote``: a domain
   is unusual when its two-sided re-ranked score exceeds ``q_update``, and the day joins when at
   least ⌈*n*/2⌉ of its *n* present domains are not; ``none``: every scored day joins.
4. **The reference**, counted in accepted days: ``expanding`` (every accepted day since the detector last learned
   afresh), ``sliding`` (the last ``window_days``), ``lagged`` (the last ``window_days``
   dated before max(D − ``lag_days``, the day after the latest burn-in ended)). The **histories** (the
   residuals, the domain raw scores, the daily scores) hold the reference days that have them: the
   reference less the burn-ins' fit days.
5. **A restart after a record: learn afresh.** The first non-dormant eligible window after a dormant stretch starts a
   new burn-in with nothing kept: a new reference and new histories, half fit and half seed days, as the first.
6. **A restart after a silence: keep.** The first eligible window after ``reset_after_days`` or more days without one
   starts a new burn-in too, and no window of it has a score, but the reference and the histories are kept. The
   burn-in's fit days join the kept reference with no residual; its seed days are forecast from the kept reference
   and the new days (all of them under ``expanding``, the last ``window_days`` otherwise), their scores ranked among
   each other when the burn-in completes, and they then join the kept histories. No earlier day's score is ranked
   again. The days of a burn-in that another silence interrupts stay in the reference, with the residuals they had,
   and are never scored. A shorter gap is bridged: the detector stays ready and carries everything over.
7. **A dormant window** (:data:`DORMANT`) learns nothing: nothing joins. Where the detector had completed its burn-in
   when the record came, the window is still scored with the state the detector then held, **for diagnostics only**:
   it is marked ``frozen`` 1, and no alarm policy reads a score so marked (``analysis.novelty.alarms.day_series``).

**The directional contrast** (:class:`Contrast`): a rung whose
configuration holds one scores, beside its features, the contrast *c* of their residuals on a direction declared in
advance (``models.novelty.contrast``). *c* enters as the residual of one more feature, read ``high``, in the rung's one
domain, so steps 2-5 rank and gate it as they rank and gate any feature: its *q* is its mid-rank among the history's
contrasts, the domain's score re-ranks that, *M* = 1 reads the domain. The rung's own features are scored and
written as every rung's are, in no domain. Seeding is leave-one-out for *c* too. A configuration without one runs
exactly as above. :func:`history_residuals` is the residual path alone, which the contrast's peers' target is fitted
from.

What it returns (:func:`score_person`): two long tables, ``participant_id``, ``date`` (the window's
date D), ``output``, ``value``, a row per output a window has (:data:`SCORE_OUTPUTS`,
``feature.<name>``, ``domain.<name>``, ``member.<model>.feature.<name>``). A window not eligible has
no row; ``joined``, ``frozen`` and ``burn_in`` are written for every eligible window, and they say its state:
dormant where ``frozen`` is 1, in burn-in where ``frozen`` is 0 and ``burn_in`` 1, ready where both are 0 (on a
dormant window ``burn_in`` says whether the detector was still in burn-in when the record came).
"""

from __future__ import annotations

import dataclasses
import math
import typing as t
import warnings

import numpy as np
import pandas as pd
from scipy.special import ndtri

from riseup.models import schema as models_schema
from riseup.models.novelty import forecasters
# The score tables' output names are their contract (models.schema), re-exported here for the scorer's callers.
from riseup.models.schema import (DOMAIN_PREFIX, FEATURE_PREFIX, MEMBER_PREFIX, SCORE_OUTPUTS, daily_output,
                                  domain_output, feature_output, member_output, z_output)
from riseup.preprocessing import schema
from riseup.preprocessing.windowing.features import day as day_features
from riseup.preprocessing.windowing.stream import StreamDays

__all__ = [
    "BURN_IN_DAYS",
    "BURN_IN_LAG_DAYS",
    "BURN_IN_MARKS",
    "CONTRAST",
    "Contrast",
    "DIRECTIONS",
    "FEATURE_PREFIX",
    "DOMAIN_PREFIX",
    "GATES",
    "MEMBER_PREFIX",
    "PersonEvents",
    "RESTART_AFRESH",
    "RESTART_KEEP",
    "RESTART_NONE",
    "RESTART_RULE",
    "SCORE_OUTPUTS",
    "ScorerConfig",
    "TOP_M",
    "WINDOWS",
    "WindowStates",
    "burn_in_marks_differ",
    "daily_output",
    "domain_output",
    "feature_output",
    "frozen_intervals",
    "history_residuals",
    "member_output",
    "midrank",
    "score_person",
    "window_states",
    "z_output",
]

#: The training windows.
WINDOWS: tuple[str, ...] = ("expanding", "sliding", "lagged")
#: The days the burn-in counts (module docstring, 1): the noon valid days, ``StreamDays.scored``.
BURN_IN_DAYS: str = "noon_valid"
#: **The burn-in rule**, the one definition: window D counts the noon valid days of its burn-in dated up to D − this.
#: A day's validity is known when the day ends, at noon on its date, so counting up to D − 1 is causal; it is the count
#: the labels' detector states make (module docstring, the states).
BURN_IN_LAG_DAYS: int = 1
#: **The restart rule** (module docstring, 5 and 6): after a silence a detector starts a new burn-in and keeps its
#: reference and histories; after a record of the condition it learns afresh; a dormant window's score is marked
#: ``frozen`` and read by no alarm policy.
RESTART_RULE: str = "keep_after_silence"
#: What a stream round's manifest (``models.novelty.rounds.ROUND_MARKS``) and a contrast target's record
#: (``models.novelty.contrast``) record of how the states were followed, compared whenever either is reused: one scored
#: or fitted under another burn-in count or restart rule does not pass as current.
BURN_IN_MARKS: dict[str, t.Any] = {"burn_in_days": BURN_IN_DAYS, "burn_in_lag_days": BURN_IN_LAG_DAYS,
                                   "restart_rule": RESTART_RULE}
#: :attr:`WindowStates.restart`: no restart on this window; a restart after a silence (the reference kept); a
#: restart with nothing kept (the detector's first window, or the first after a record's dormancy).
RESTART_NONE, RESTART_KEEP, RESTART_AFRESH = 0, 1, 2


def burn_in_marks_differ(record: t.Mapping[str, t.Any]) -> str | None:
    """How ``record`` (a stream round's manifest, a contrast target's record) records the burn-in count and the
    restart rule other than :data:`BURN_IN_MARKS`, in words; ``None`` when it records every mark as this code does. The one definition of
    marks that differ, for the rounds (``rounds.check_reused``) and the contrast targets (``contrast.read``): a mark
    absent (a record made before they were recorded) or of another value."""
    absent = [k for k in BURN_IN_MARKS if k not in record]
    other = {k: record[k] for k, v in BURN_IN_MARKS.items() if k in record and record[k] != v}
    if not absent and not other:
        return None
    if not other:
        return f"records none of {absent} (it was made before they were recorded)"
    return f"records {other}" + (f" and none of {absent}" if absent else "")


#: The update gates.
GATES: tuple[str, ...] = ("vote", "none")
#: A feature's one-sided directions; a feature named in none is two-sided.
DIRECTIONS: tuple[str, ...] = models_schema.FEATURE_DIRECTIONS
#: The *M* of the daily score, the mean of the top *M* domain scores: ``models.schema.TOP_M``, re-exported.
TOP_M: tuple[int, ...] = models_schema.TOP_M
#: The directional contrast's name as one more scored column (:class:`Contrast`): never a feature output, read
#: ``high``.
CONTRAST: str = "contrast"
#: How far a contrast target may stray from a correlation matrix (symmetric, unit diagonal, entries in [-1, 1]) by
#: rounding alone.
_TARGET_TOLERANCE: float = 1e-9


@dataclasses.dataclass(frozen=True)
class Contrast:
    """The directional contrast a detector scores: its features, its
    direction and the peers' target its correlation is shrunk toward (``models.novelty.contrast``).

    Attributes
    ----------
    positions : tuple of int
        The contrast's features as positions in :attr:`ScorerConfig.features`, in the rung's domain's order: the order
        of ``v`` and of ``target``'s rows and columns.
    v : tuple of float
        The declared direction (``contrast.direction_vector``: +1 for a ``high`` feature, −1 for a ``low`` one).
    target : tuple of tuple of float
        *T*, ``k × k``: the peers' mean within-person correlation of the same residuals (``contrast.fit_or_reuse``).
    """

    positions: tuple[int, ...]
    v: tuple[float, ...]
    target: tuple[tuple[float, ...], ...]

    def __post_init__(self) -> None:
        k = len(self.positions)
        if k < 2 or len(set(self.positions)) != k or any(isinstance(p, bool) or not isinstance(p, int) or p < 0
                                                         for p in self.positions):
            raise ValueError(f"a contrast reads two or more distinct feature positions, got {self.positions!r}")
        v = np.asarray(self.v, dtype="float64")
        if v.shape != (k,) or not np.isfinite(v).all() or (v == 0).any():
            raise ValueError(f"a contrast's direction is one finite, non-zero number per feature, got {self.v!r}")
        target = np.asarray(self.target, dtype="float64")
        if target.shape != (k, k) or not np.isfinite(target).all():
            raise ValueError(f"a contrast's target is a finite {k} x {k} matrix, got shape {target.shape}")
        if (np.abs(target - target.T).max() > _TARGET_TOLERANCE
                or np.abs(np.diag(target) - 1.0).max() > _TARGET_TOLERANCE
                or np.abs(target).max() > 1.0 + _TARGET_TOLERANCE):
            raise ValueError("a contrast's target is a correlation matrix: symmetric, a unit diagonal, entries in "
                             "[-1, 1]")



@dataclasses.dataclass(frozen=True)
class ScorerConfig:
    """What one detector is: the scorer setting, the domains and the task's silence settings.

    Attributes
    ----------
    forecasters : tuple of (str, str)
        ``(model key, forecaster)`` per member (:data:`forecasters.FORECASTERS`): one for a
        single-forecaster model, two or more for an ensemble, run under one gate.
    window, window_days, lag_days
        The training window (:data:`WINDOWS`), its length in accepted days, and the lag (``lagged``
        only; ``None`` otherwise).
    gate, q_update
        The update gate (:data:`GATES`) and its threshold (``vote`` only; ``None`` otherwise).
    domains : tuple of (str, tuple of str)
        Each domain and its features, in order.
    direction : tuple of (str, str)
        ``(feature, "low" | "high")``; a feature absent is two-sided.
    min_history_days : int
        The burn-in, in noon valid days (the task's ``min_history_days``; module docstring, 1); its first half fits.
    reset_after_days : int
        The silence: after a run of at least this many calendar days with no eligible window the detector starts a
        new burn-in, keeping its reference (module docstring, 6). The labels' silence days, for the labels' states.
    features : tuple of str
        Every feature scored, names of ``windowing/features/day.ALL_FEATURES``: the rung's list
        (``models.novelty.experiment.rung_features``), by default the first feature list.
    contrast : Contrast or None
        The directional contrast this detector scores in its one domain (module docstring), or ``None`` for none: a
        detector without one runs exactly as it did before the field existed.
    """

    forecasters: tuple[tuple[str, str], ...]
    window: str
    window_days: int
    lag_days: int | None
    gate: str
    q_update: float | None
    domains: tuple[tuple[str, tuple[str, ...]], ...]
    direction: tuple[tuple[str, str], ...]
    min_history_days: int
    reset_after_days: int
    features: tuple[str, ...] = day_features.FEATURES
    contrast: Contrast | None = None

    def __post_init__(self) -> None:
        if not self.forecasters or any(f not in forecasters.FORECASTERS for _, f in self.forecasters):
            raise ValueError(f"a detector runs one or more of {list(forecasters.FORECASTERS)}, got {self.forecasters}")
        if self.window not in WINDOWS:
            raise ValueError(f"window is one of {list(WINDOWS)}, got {self.window!r}")
        if self.gate not in GATES:
            raise ValueError(f"gate is one of {list(GATES)}, got {self.gate!r}")
        if self.window != "expanding" and (not isinstance(self.window_days, int) or self.window_days < 1):
            raise ValueError(f"window_days is a positive whole number, got {self.window_days!r}")
        if self.window == "lagged" and (self.lag_days is None or self.lag_days < 1):
            raise ValueError(f"the lagged window needs lag_days, a positive whole number, got {self.lag_days!r}")
        if self.gate == "vote" and (self.q_update is None or not 0 < self.q_update < 1):
            raise ValueError(f"the vote gate needs q_update in (0, 1), got {self.q_update!r}")
        if self.min_history_days < 2 or self.min_history_days % 2:
            raise ValueError(f"min_history_days is an even number of at least 2 (half fit, half seed), got "
                             f"{self.min_history_days!r}")
        if self.reset_after_days < 1:
            raise ValueError(f"reset_after_days is a positive whole number, got {self.reset_after_days!r}")
        if len(set(self.features)) != len(self.features) or set(self.features) - set(day_features.ALL_FEATURES):
            raise ValueError(f"features are distinct names of {list(day_features.ALL_FEATURES)}, got "
                             f"{list(self.features)}")
        named = {f for _, fs in self.domains for f in fs}
        unknown = sorted((named | {f for f, _ in self.direction}) - set(self.features))
        if unknown:
            raise ValueError(f"feature(s) {unknown} are not in the detector's feature list {list(self.features)}")
        if any(d not in DIRECTIONS for _, d in self.direction):
            raise ValueError(f"a direction is one of {list(DIRECTIONS)}, got {dict(self.direction)}")
        if self.contrast is not None:
            self._check_contrast()

    def _check_contrast(self) -> None:
        """A contrast's configuration: one forecaster (an ensemble has no one residual vector), one domain, whose
        features are the contrast's in its order, none circular, each read in the direction ``v``'s sign says."""
        contrast = self.contrast
        if len(self.forecasters) != 1:
            raise ValueError("a directional contrast reads one forecaster's residuals, and an ensemble runs "
                             f"{len(self.forecasters)}")
        if len(self.domains) != 1:
            raise ValueError(f"a directional contrast scores one domain, got {len(self.domains)}")
        if max(contrast.positions) >= len(self.features):
            raise ValueError(f"the contrast's positions {list(contrast.positions)} are outside the detector's "
                             f"{len(self.features)} features")
        named = tuple(self.features[p] for p in contrast.positions)
        if named != tuple(self.domains[0][1]):
            raise ValueError(f"the contrast's features {list(named)} are not its domain's {list(self.domains[0][1])}")
        circular = [f for f in named if f in day_features.CIRCULAR]
        if circular:
            raise ValueError(f"a directional contrast reads no circular feature, got {circular}")
        sides = dict(self.direction)
        wrong = [f for f, x in zip(named, contrast.v) if sides.get(f) != ("high" if x > 0 else "low")]
        if wrong:
            raise ValueError(f"the contrast's direction disagrees with the detector's on {wrong}")


@dataclasses.dataclass(frozen=True)
class PersonEvents:
    """One person's knowledge dates: when an episode became known, and when learning may resume."""

    known: pd.DatetimeIndex
    over: pd.DatetimeIndex


def frozen_intervals(events: PersonEvents) -> list[tuple[int, int | None]]:
    """The detector's frozen stretches as day numbers ``(first, last)``, last ``None`` for open-ended (module docstring).

    Frozen while any episode is open: each ``known`` date opens one episode, each ``over`` date
    closes the earliest open one, and a stretch runs from a ``known`` that opens it, with none open
    before, to the day before the ``over`` that leaves none open -- the latest ``over`` that follows. An
    ``over`` is the first day after the labels' dormancy, so a stretch ends on the last dormant day and the window
    dated with the ``over`` is not frozen. An ``over`` with no episode open
    closes nothing. On a day holding both, the ``over`` is read first, so a ``known`` on the ``over`` day opens a
    stretch that abuts the one closed. Stretches that abut (no day between them) are merged; one with no closing
    ``over`` stays frozen to the end.
    """
    dated = sorted([(int(d), 0) for d in _day_numbers(events.over)] + [(int(d), 1) for d in _day_numbers(events.known)])
    stretches: list[list[int | None]] = []
    open_, start = 0, None
    for d, is_known in dated:
        if is_known:
            if open_ == 0:
                start = d
            open_ += 1
        elif open_ > 0:
            open_ -= 1
            if open_ == 0:
                last = d - 1                    # the last dormant day; the over's own window is not frozen
                if stretches and stretches[-1][1] is not None and start <= stretches[-1][1] + 1:
                    stretches[-1][1] = last
                else:
                    stretches.append([start, last])
    if open_ > 0:
        if stretches and stretches[-1][1] is not None and start <= stretches[-1][1] + 1:
            stretches[-1][1] = None
        else:
            stretches.append([start, None])
    return [(int(a), None if b is None else int(b)) for a, b in stretches]


def _day_numbers(index: pd.DatetimeIndex | t.Sequence) -> np.ndarray:
    values = pd.DatetimeIndex(index).normalize().values.astype("datetime64[D]")
    return values.astype("int64")


@dataclasses.dataclass(frozen=True)
class WindowStates:
    """Each window's state (module docstring, the states): :func:`window_states`' result, one entry per window.

    Attributes
    ----------
    eligible : numpy.ndarray
        bool: the window is a noon valid day. Every other array is false or 0 on a window that is not.
    dormant : numpy.ndarray
        bool: the window lies in a dormant stretch after a record (:func:`frozen_intervals`).
    burn_in : numpy.ndarray
        bool: fewer than ``min_history_days`` days of the window's burn-in are known when it opens. On a dormant
        window, the count is the one the detector held when the record came.
    counted : numpy.ndarray
        int64: the burn-in's valid days known when the window opens.
    restart : numpy.ndarray
        int8: :data:`RESTART_KEEP` or :data:`RESTART_AFRESH` on the first window of a burn-in, :data:`RESTART_NONE`
        on every other. Never on a dormant window.
    """

    eligible: np.ndarray
    dormant: np.ndarray
    burn_in: np.ndarray
    counted: np.ndarray
    restart: np.ndarray

    @property
    def ready(self) -> np.ndarray:
        """bool: the detector is ready on the window, so it scores it and may raise an alarm on it."""
        return self.eligible & ~self.dormant & ~self.burn_in


def window_states(day_numbers: np.ndarray, eligible: np.ndarray, events: PersonEvents, *, min_history_days: int,
                  silence_days: int) -> WindowStates:
    """Each window's state: **the one definition** of when a detector is in burn-in, dormant or ready (module
    docstring, the states), read by the per-person scorer and the population comparator alike.

    Parameters
    ----------
    day_numbers : numpy.ndarray
        The windows' dates as day numbers, ascending.
    eligible : numpy.ndarray
        bool: the noon valid days among them.
    events : PersonEvents
        The person's knowledge dates: the dormant stretches after a record.
    min_history_days : int
        The burn-in, in valid days.
    silence_days : int
        A run of at least this many days in a row with no valid day is a silence: the first valid day after it
        starts a new burn-in. The run is counted over every valid day, those inside a dormant stretch included.
    """
    day_numbers = np.asarray(day_numbers, dtype="int64")
    eligible = np.asarray(eligible, dtype=bool)
    n = len(day_numbers)
    dormant = np.zeros(n, dtype=bool)
    burn_in = np.zeros(n, dtype=bool)
    counted = np.zeros(n, dtype="int64")
    restart = np.zeros(n, dtype="int8")
    stretches = frozen_intervals(events)
    count = 0                           # the current burn-in's non-dormant valid days dated before the window
    last_valid: int | None = None       # the latest valid day, dormant or not: what a silence is counted from
    last_awake: int | None = None       # the latest non-dormant valid day
    for i in np.flatnonzero(eligible).tolist():
        day = int(day_numbers[i])
        if any(first <= day and (last is None or day <= last) for first, last in stretches):
            dormant[i] = True
        else:
            # A dormant stretch since the latest non-dormant valid day, whether or not it held a valid day.
            since = None if last_awake is None else last_awake + 1
            if since is None or any(first < day and (last is None or last >= since) for first, last in stretches):
                count, restart[i] = 0, RESTART_AFRESH
            elif day - last_valid - 1 >= int(silence_days):
                count, restart[i] = 0, RESTART_KEEP
            last_awake = day
        counted[i] = count
        burn_in[i] = count < int(min_history_days)
        if not dormant[i]:
            count += 1
        last_valid = day
    return WindowStates(eligible=eligible, dormant=dormant, burn_in=burn_in, counted=counted, restart=restart)


def midrank(value: float, history: np.ndarray) -> float:
    """``(#{h < v} + ½ #{h = v} + ½) / (n + 1)`` over the ``n`` non-missing values of ``history``; NaN for none."""
    h = history[~np.isnan(history)]
    if np.isnan(value) or h.size == 0:
        return float("nan")
    return float(((h < value).sum() + 0.5 * (h == value).sum() + 0.5) / (h.size + 1))


def _midrank_columns(values: np.ndarray, history: np.ndarray) -> np.ndarray:
    """:func:`midrank` of each column's value among that column of ``history`` (``(r, C)``), all columns at once."""
    present = ~np.isnan(history)
    n = present.sum(axis=0)
    with np.errstate(invalid="ignore"):
        less = (history < values[None, :]).sum(axis=0)
        equal = (history == values[None, :]).sum(axis=0)
    out = (less + 0.5 * equal + 0.5) / (n + 1)
    return np.where(np.isnan(values) | (n == 0), np.nan, out)


def _leave_one_out(values: np.ndarray) -> np.ndarray:
    """Each row's :func:`midrank` among the other rows, column by column (``(r, C)``): how the seeds score each other."""
    out = np.full(values.shape, np.nan)
    for j in range(values.shape[1]):
        col = values[:, j]
        present = ~np.isnan(col)
        n = int(present.sum()) - 1
        if n < 1:
            continue
        x = col[present]
        less = (x[None, :] < x[:, None]).sum(axis=1)
        equal = (x[None, :] == x[:, None]).sum(axis=1) - 1
        out[np.flatnonzero(present), j] = (less + 0.5 * equal + 0.5) / (n + 1)
    return out


def _membership(columns: list[np.ndarray], n_features: int) -> np.ndarray:
    """``(F, D)``: 1 where a feature is in a domain."""
    out = np.zeros((n_features, len(columns)))
    for d, cols in enumerate(columns):
        out[cols, d] = 1.0
    return out


def _domain_means(u: np.ndarray, membership: np.ndarray) -> np.ndarray:
    """Each domain's mean unusualness over its present features (rows: days), NaN where none is present."""
    present = ~np.isnan(u)
    total = np.where(present, u, 0.0) @ membership
    count = present.astype("float64") @ membership
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(count > 0, total / count, np.nan)


def _top_m(scores: np.ndarray, m: int) -> float:
    present = scores[~np.isnan(scores)]
    if present.size < m:
        return float("nan")
    return float(np.sort(present)[-m:].mean())


def score_person(
    days: StreamDays,
    features: pd.DataFrame,
    events: PersonEvents,
    config: ScorerConfig,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One person's scores (module docstring): the ``scores`` and the ``feature_scores`` rows, long, no ``run_id``.

    Parameters
    ----------
    days : StreamDays
        The person's windows (``windowing/stream.stream_windows``): their eligible windows are the noon valid days
        the burn-in counts.
    features : pandas.DataFrame
        Their features, one row per window (``windowing/features/day.day_features``).
    events : PersonEvents
        Their knowledge dates.
    config : ScorerConfig

    Returns
    -------
    (scores, feature_scores) : tuple of pandas.DataFrame
        Each ``participant_id``, ``date``, ``output``, ``value``. ``joined``, ``frozen`` and ``burn_in`` are written on
        every eligible window and only on those (``models.schema.BURN_IN_OUTPUT``).
    """
    run = _run(days, features, events, config, score=True)
    return _tables(days, processed=run.processed, joined=run.joined, frozen=run.frozen, burn_in=run.burn_in,
                   daily=run.daily, z=run.z, q=run.q, dom_dir=run.dom_dir, member_q=run.member_q,
                   names=list(config.features), domain_names=[d for d, _ in config.domains],
                   members=list(config.forecasters))


def history_residuals(days: StreamDays, features: pd.DataFrame,
                      config: ScorerConfig) -> tuple[pd.DatetimeIndex, np.ndarray]:
    """The residuals one person's histories hold over their whole record, and nothing scored: the scorer's residual
    path alone (module docstring, 1, 2, 4 and 6), with no events, so nothing is dormant, and a new burn-in after every
    silence of ``reset_after_days``, the reference kept.

    What the directional contrast's peers' target is fitted from (``models.novelty.contrast``): the same forecasts and
    residuals a scored person's histories hold, at the same window setting. Under gate ``none`` which days join does
    not depend on their scores, so no score is computed.

    Returns
    -------
    (dates, residuals)
        The windows whose residuals entered a history (each burn-in's seed days, and every scored day, since every
        one joins), in window order; their residuals, ``(rows, len(config.features))`` float64, NaN where a feature has
        no value or no forecast.

    Raises
    ------
    ValueError
        A configuration with the vote gate (which reads the scores), an ensemble, or a contrast.
    """
    if config.gate != "none" or len(config.forecasters) != 1 or config.contrast is not None:
        raise ValueError("the residual path runs one forecaster under gate none with no contrast: the vote gate reads "
                         "the scores it skips, and an ensemble has no one residual vector")
    empty = PersonEvents(known=pd.DatetimeIndex([]), over=pd.DatetimeIndex([]))
    run = _run(days, features, empty, config, score=False)
    rows = np.flatnonzero(run.has_history)
    return days.dates[rows], run.residual[0][rows][:, :len(config.features)]


@dataclasses.dataclass
class _Run:
    """What :func:`_run` leaves: every window's flags, residuals and scores (NaN where none)."""

    processed: np.ndarray
    joined: np.ndarray
    frozen: np.ndarray
    burn_in: np.ndarray
    has_history: np.ndarray
    residual: np.ndarray
    member_q: np.ndarray
    q: np.ndarray
    dom_dir: np.ndarray
    daily: np.ndarray
    z: np.ndarray


def _run(days: StreamDays, features: pd.DataFrame, events: PersonEvents, config: ScorerConfig, *,
         score: bool) -> _Run:
    """The detector's life, window by window (module docstring), for :func:`score_person` and, with ``score`` false
    (gate ``none``, whose joins read no score), the residual path alone for :func:`history_residuals`.

    A contrast (:class:`Contrast`) is one more column of the residuals, after the features: on a scored window its
    value is ``contrast.value`` of the window's residuals on the contrast's features against the history's; on the
    seed days ``contrast.leave_one_out``. It is read ``high`` and is its domain's only member.
    """
    n = len(days)
    names = list(config.features)
    X = features[names].to_numpy(dtype="float64") if n else np.zeros((0, len(names)))
    dnum = _day_numbers(days.dates)
    weekend = days.dates.dayofweek.to_numpy() >= 5
    eligible = np.asarray(days.scored, dtype=bool)      # the noon valid days the burn-in counts (module docstring)
    periods = np.array([day_features.CIRCULAR.get(f, np.nan) for f in names], dtype="float64")
    position = {f: j for j, f in enumerate(names)}
    sides = dict(config.direction)
    kinds = models_schema.direction_kinds(names, sides)
    members = list(config.forecasters)
    n_members, n_features = len(members), len(names)
    contrast = config.contrast
    if contrast is None:
        columns = [np.array([position[f] for f in fs], dtype="int64") for _, fs in config.domains]
        n_columns = n_features
    else:
        from riseup.models.novelty import contrast as contrast_mod

        picked = np.asarray(contrast.positions, dtype="int64")
        v, target = np.asarray(contrast.v, dtype="float64"), np.asarray(contrast.target, dtype="float64")
        columns = [np.array([n_features], dtype="int64")]       # the domain holds the contrast alone
        n_columns = n_features + 1
        kinds = np.concatenate([kinds, models_schema.direction_kinds([CONTRAST], {CONTRAST: "high"})])
    membership = _membership(columns, n_columns)
    n_domains = len(columns)
    half = config.min_history_days // 2

    residual = np.full((n_members, n, n_columns), np.nan)
    member_q = np.full((n_members, n, n_columns), np.nan)
    q = np.full((n, n_columns), np.nan)
    raw_two = np.full((n, n_domains), np.nan)
    raw_dir = np.full((n, n_domains), np.nan)
    dom_two = np.full((n, n_domains), np.nan)
    dom_dir = np.full((n, n_domains), np.nan)
    daily = np.full((n, len(TOP_M)), np.nan)
    z = np.full((n, len(TOP_M)), np.nan)
    processed = np.zeros(n, dtype=bool)
    joined = np.zeros(n, dtype=bool)
    is_frozen = np.zeros(n, dtype=bool)
    in_burn_in = np.zeros(n, dtype=bool)
    has_history = np.zeros(n, dtype=bool)   # a day whose residuals and scores enter the histories

    states = window_states(dnum, eligible, events, min_history_days=config.min_history_days,
                           silence_days=config.reset_after_days)

    accepted: list[int] = []                    # the days that joined since the detector last learned afresh
    burn_seeds: list[int] = []                  # the current burn-in's seed days
    burn_in_end: int | None = None
    seeded = False                              # the current burn-in's seed days have been scored
    kept = False                                # the current burn-in follows a silence: a reference was kept

    def residuals_of(i: int, reference: np.ndarray) -> np.ndarray:
        out = np.full((n_members, n_features), np.nan)
        for m, (_, name) in enumerate(members):
            fc = forecasters.forecast(name, X[reference], weekend[reference], today_weekend=bool(weekend[i]),
                                      periods=periods)
            r = X[i] - fc
            circular = ~np.isnan(periods)
            r[circular] = forecasters.wrap(r[circular], periods[circular])
            out[m] = r
        return out

    def combined(qs: np.ndarray) -> np.ndarray:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)  # a feature no member is ready for: NaN
            return np.nanmean(qs, axis=0)

    def seed() -> None:
        """Each seed day of the burn-in that completes scored against its other seed days, which seeds the histories
        or, after a silence, adds to the kept ones (module docstring, 1 and 6). No earlier day is ranked again."""
        seeds = np.array(burn_seeds, dtype="int64")
        if seeds.size == 0:
            return
        if contrast is not None:
            residual[0, seeds, n_features] = contrast_mod.leave_one_out(residual[0][np.ix_(seeds, picked)], v, target)
        for m in range(n_members):
            member_q[m, seeds] = _leave_one_out(residual[m, seeds])
        q[seeds] = combined(member_q[:, seeds])
        two, directional = models_schema.unusualness(q[seeds], kinds)
        raw_two[seeds] = _domain_means(two, membership)
        raw_dir[seeds] = _domain_means(directional, membership)
        dom_two[seeds] = _leave_one_out(raw_two[seeds])
        dom_dir[seeds] = _leave_one_out(raw_dir[seeds])
        for k, m in enumerate(TOP_M):
            daily[seeds, k] = [_top_m(dom_dir[s], m) for s in seeds]

    def reference_at(day: int) -> np.ndarray:
        acc = np.asarray(accepted, dtype="int64")
        if config.window == "expanding":
            return acc
        if config.window == "sliding":
            return acc[-config.window_days:]
        cutoff = max(day - int(config.lag_days), int(burn_in_end) + 1)
        before = acc[dnum[acc] < cutoff]
        return before[-config.window_days:]

    def burn_in_reference() -> np.ndarray:
        """What a seed day is forecast from: every day joined so far, the kept ones included; after a silence a
        sliding or lagged reference holds its last ``window_days`` of them (module docstring, 6)."""
        acc = np.asarray(accepted, dtype="int64")
        return acc if not kept or config.window == "expanding" else acc[-config.window_days:]

    for i in np.flatnonzero(eligible).tolist():
        day = int(dnum[i])
        frozen = bool(states.dormant[i])
        if states.restart[i] == RESTART_AFRESH:
            accepted, burn_seeds, seeded, burn_in_end, kept = [], [], False, None, False
        elif states.restart[i] == RESTART_KEEP:
            burn_seeds, seeded, burn_in_end, kept = [], False, None, True
        processed[i], is_frozen[i] = True, frozen
        if states.burn_in[i]:
            in_burn_in[i] = True
            if frozen:
                continue
            if states.counted[i] >= half:  # a seed day: forecast out of sample from the reference so far, joins
                residual[:, i, :n_features] = residuals_of(i, burn_in_reference())
                has_history[i] = True
                burn_seeds.append(i)
            accepted.append(i)
            joined[i] = True
            continue
        if not seeded:
            if score:
                seed()
            seeded = True
            burn_in_end = int(dnum[accepted[-1]]) if accepted else day - 1
        reference = reference_at(day)
        history = reference[has_history[reference]]
        residual[:, i, :n_features] = residuals_of(i, reference)
        if score:
            if contrast is not None:
                residual[0, i, n_features] = contrast_mod.value(residual[0, i, picked],
                                                                residual[0][np.ix_(history, picked)], v, target)
            for m in range(n_members):
                member_q[m, i] = _midrank_columns(residual[m, i], residual[m, history])
            q[i] = combined(member_q[:, i])
            two, directional = models_schema.unusualness(q[i], kinds)
            raw_two[i] = _domain_means(two, membership)
            raw_dir[i] = _domain_means(directional, membership)
            dom_two[i] = _midrank_columns(raw_two[i], raw_two[history])
            dom_dir[i] = _midrank_columns(raw_dir[i], raw_dir[history])
            for k, m in enumerate(TOP_M):
                daily[i, k] = _top_m(dom_dir[i], m)
                rank = midrank(daily[i, k], daily[history, k])
                z[i, k] = float(ndtri(rank)) if not math.isnan(rank) else float("nan")
        if frozen:
            continue
        if config.gate == "none":
            joins = True
        else:
            present = dom_two[i][~np.isnan(dom_two[i])]
            calm = int((present <= float(config.q_update)).sum())
            joins = calm >= math.ceil(present.size / 2)
        if joins:
            accepted.append(i)
            joined[i] = True
            has_history[i] = True

    return _Run(processed=processed, joined=joined, frozen=is_frozen, burn_in=in_burn_in, has_history=has_history,
                residual=residual, member_q=member_q, q=q, dom_dir=dom_dir, daily=daily, z=z)


def _long(pid: str, dates: pd.DatetimeIndex, rows: np.ndarray, values: np.ndarray, output: str) -> pd.DataFrame:
    keep = rows & ~np.isnan(values)
    return pd.DataFrame({"participant_id": pid, "date": dates[keep], "output": output, "value": values[keep]})


def _tables(days: StreamDays, *, processed, joined, frozen, burn_in, daily, z, q, dom_dir, member_q, names,
            domain_names, members) -> tuple[pd.DataFrame, pd.DataFrame]:
    pid, dates = days.participant_id, days.dates
    # A burn-in window has no score: its seed days' scores are internal, the histories' seeds (score_person).
    scored = processed & ~burn_in
    scores = [_long(pid, dates, processed, flag.astype("float64"), name)
              for name, flag in (("joined", joined), ("frozen", frozen), (models_schema.BURN_IN_OUTPUT, burn_in))]
    for k, m in enumerate(TOP_M):
        scores.append(_long(pid, dates, scored, daily[:, k], daily_output(m)))
        scores.append(_long(pid, dates, scored, z[:, k], z_output(m)))
    feats = [_long(pid, dates, scored, q[:, j], feature_output(f)) for j, f in enumerate(names)]
    feats += [_long(pid, dates, scored, dom_dir[:, d], domain_output(name)) for d, name in enumerate(domain_names)]
    if len(members) > 1:
        feats += [_long(pid, dates, scored, member_q[m, :, j], member_output(model, f))
                  for m, (model, _) in enumerate(members) for j, f in enumerate(names)]
    return _frame(scores), _frame(feats)


def _frame(parts: list[pd.DataFrame]) -> pd.DataFrame:
    parts = [p for p in parts if len(p)]
    columns = {schema.PARTICIPANT_ID_COLUMN: "string", "date": "datetime64[ns]", "output": "string",
               "value": "float64"}
    if not parts:
        return pd.DataFrame({c: pd.Series(dtype=d) for c, d in columns.items()})
    out = pd.concat(parts, ignore_index=True)
    return out.astype(columns).sort_values(["date", "output"], kind="stable").reset_index(drop=True)
