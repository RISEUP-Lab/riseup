"""Webster's rescoring rules for minute-level Cole–Kripke sleep/wake scores.

An independent implementation of the published method: no code is copied from pyActigraphy or
any other implementation, whose behaviour at the points the paper leaves open it follows (below).

Cole et al. (1992) score each minute asleep or awake, then apply the five rescoring rules of
Webster et al. (1982), which turn short sleep inside long wake back into wake:

- **(a)** after at least 4 minutes scored as wake, the next 1 minute scored as sleep is rescored
  wake;
- **(b)** after at least 10 minutes of wake, the next 3 minutes of sleep are rescored wake;
- **(c)** after at least 15 minutes of wake, the next 4 minutes of sleep are rescored wake;
- **(d)** 6 minutes or less of sleep surrounded by at least 10 minutes of wake, before and after,
  is rescored wake;
- **(e)** 10 minutes or less of sleep surrounded by at least 20 minutes of wake, before and after,
  is rescored wake.

``skdh`` documents its ``compute_sleep_predictions(..., rescore=True)`` as these rules, but its
code builds rule (d)'s mask as an integer array and indexes with it, so it erases the first one
or two runs of every day window, tests a bout's position instead of the wake around it, and has
no rule (e). This module states the
rules as published; ``sleep_window.detect_sleep`` puts them in place of skdh's inside
``skdh.sleep.sleep.Sleep``, so skdh's endpoints and its per-minute output are computed from them.

**What the paper leaves open is answered by the reference implementation**, pyActigraphy's
``rescore`` (``pyActigraphy/sleep/scoring/utils.py``), followed exactly:

- *Order.* Every rule reads the **original** Cole–Kripke scores, and a minute any rule rescores
  is wake; no rule sees another's output (``rescore`` multiplies the five rules' masks).
- *Rules (a)–(c)* rescore the first 1, 3 or 4 minutes of a sleep run **at least that long**, when
  the minutes just before it are all wake (``rescore_if_preceded``, which searches sleep runs of
  ``min_length=n_periods``). A shorter run is left to the other rules.
- *Rules (d)–(e)* rescore the whole stretch between two wake runs of at least 10 (20) minutes
  when that stretch is at most 6 (10) minutes long (``rescore_if_surrounded``), whatever short
  wake it holds.
- *The edges.* Only scored minutes count: a sleep run at the start of the series has no wake
  before it, so no rule rescores it, and one at the end has none after it, so (d) and (e) never
  do. The series is one skdh day window.

References
----------
Cole RJ, Kripke DF, Gruen W, Mullaney DJ, Gillin JC (1992). Automatic sleep/wake identification
from wrist activity. *Sleep* 15(5):461–469. doi:10.1093/sleep/15.5.461.

Webster JB, Kripke DF, Messin S, Mullaney DJ, Wyborney G (1982). An activity-based sleep monitor
system for ambulatory use. *Sleep* 5(4):389–399. doi:10.1093/sleep/5.4.389.

Hammad G et al. (2021). pyActigraphy: open-source python package for actigraphy data
visualization and analysis. *PLoS Comput Biol* 17(10):e1009514;
``pyActigraphy/sleep/scoring/utils.py`` (``rescore``), github.com/ghammad/pyActigraphy.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class WebsterRule:
    """One of Webster's rules, as minute counts.

    Attributes
    ----------
    name : str
        ``"a"`` to ``"e"``, the letters Cole et al. (1992) give them.
    kind : str
        ``"after_wake"``: the first ``sleep_minutes`` of a sleep run of at least that length,
        after at least ``wake_minutes`` of wake. ``"surrounded"``: a stretch of at most
        ``sleep_minutes`` between two wake runs of at least ``wake_minutes`` each.
    wake_minutes : int
        The wake that must precede (``after_wake``) or surround (``surrounded``) the sleep.
    sleep_minutes : int
        Minutes rescored (``after_wake``), or the longest stretch rescored (``surrounded``).
    """

    name: str
    kind: str
    wake_minutes: int
    sleep_minutes: int


#: Webster's five rules as Cole et al. (1992) state them. The one definition: the rescoring, the
#: per-rule diagnostic and the tests all read it.
RULES: tuple[WebsterRule, ...] = (
    WebsterRule("a", "after_wake", wake_minutes=4, sleep_minutes=1),
    WebsterRule("b", "after_wake", wake_minutes=10, sleep_minutes=3),
    WebsterRule("c", "after_wake", wake_minutes=15, sleep_minutes=4),
    WebsterRule("d", "surrounded", wake_minutes=10, sleep_minutes=6),
    WebsterRule("e", "surrounded", wake_minutes=20, sleep_minutes=10),
)


def _runs(asleep: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run-length encoding of a boolean series: ``(starts, lengths, values)``."""
    n = asleep.size
    if n == 0:
        empty = np.array([], dtype=np.int64)
        return empty, empty, np.array([], dtype=bool)
    change = np.flatnonzero(asleep[1:] != asleep[:-1]) + 1
    starts = np.concatenate(([0], change))
    lengths = np.diff(np.concatenate((starts, [n])))
    return starts, lengths, asleep[starts]


def webster_rule_masks(predictions: np.ndarray) -> dict[str, np.ndarray]:
    """The minutes each of Webster's rules rescores to wake, each rule on the original scores.

    Parameters
    ----------
    predictions : numpy.ndarray
        ``(M,)`` per-minute Cole–Kripke scores, ``1`` asleep and ``0`` awake, **before** any
        rescoring (``skdh``'s ``compute_sleep_predictions(..., rescore=False)``).

    Returns
    -------
    dict of str to numpy.ndarray
        One boolean ``(M,)`` mask per rule in :data:`RULES`, keyed ``"a"`` to ``"e"``: ``True``
        where that rule turns a minute scored asleep into wake. The masks overlap; a minute is
        rescored when any of them holds (:func:`webster_rescore`). Kept separate so the effect of
        each rule can be counted, minute by minute.
    """
    asleep = np.asarray(predictions).astype(bool)
    masks = {rule.name: np.zeros(asleep.size, dtype=bool) for rule in RULES}
    starts, lengths, values = _runs(asleep)
    ends = starts + lengths
    for rule in RULES:
        mask = masks[rule.name]
        if rule.kind == "after_wake":
            # pyActigraphy's rescore_if_preceded: a sleep run of at least sleep_minutes whose
            # wake_minutes before it are all wake. Runs alternate, so that is the wake run just
            # before it being at least that long; the first run has none before it.
            for i in np.flatnonzero(values & (lengths >= rule.sleep_minutes)):
                if i > 0 and lengths[i - 1] >= rule.wake_minutes:
                    mask[starts[i]:starts[i] + rule.sleep_minutes] = True
        else:
            # pyActigraphy's rescore_if_surrounded: the stretch between two consecutive wake
            # runs of at least wake_minutes, when it is at most sleep_minutes long.
            long_wake = np.flatnonzero(~values & (lengths >= rule.wake_minutes))
            for before, after in zip(long_wake[:-1], long_wake[1:]):
                if starts[after] - ends[before] <= rule.sleep_minutes:
                    mask[ends[before]:starts[after]] = True
        mask &= asleep
    return masks


def webster_rescore(predictions: np.ndarray) -> np.ndarray:
    """Apply Webster's rules (a)–(e) to minute-level Cole–Kripke scores.

    Parameters
    ----------
    predictions : numpy.ndarray
        ``(M,)`` per-minute scores, ``1`` asleep and ``0`` awake, before rescoring.

    Returns
    -------
    numpy.ndarray
        The rescored scores, same shape and dtype as ``predictions``: every minute any rule of
        :func:`webster_rule_masks` rescores is ``0``, every other minute unchanged. Wake is never
        rescored to sleep.
    """
    predictions = np.asarray(predictions)
    rescored = predictions.copy()
    masks = webster_rule_masks(predictions)
    rescored[np.logical_or.reduce(list(masks.values()))] = 0
    return rescored


__all__ = ["RULES", "WebsterRule", "webster_rescore", "webster_rule_masks"]
