"""A permutation control read on the mean of its draws, and its original rung's permutation p-value.

A **permutation control** (``models.experiment``, a rung with ``"permute_targets":
"persons"``) is a rung's twin fitted and scored on each person's class permuted
among the people of their part; each of its seeds is one **draw**, one
permutation. With no leak every draw's expected AUROC is exactly 0.5: a person
keeps one class, each part its class counts, and the AUROC is computed per fold.
A leak shifts every draw, so it shows as a shift of their mean. Two readings come
from the same draws:

- :func:`read_draws` -- the draws' mean tested against :data:`CHANCE` by a
  **two-sided Student's t test** at the reading's level, half of it on each
  side, on the draws' own standard deviation over the square root of their
  number *B*, with *B* - 1 degrees of freedom. The draws' own spread carries
  the folds' correlation that one draw's people-resampling interval cannot see
  (each fold's permuted labels are part of every other fold's training data),
  so the test fires on chance at its stated rate. A mean above chance is
  flagged :data:`ABOVE` (a possible leak), below it :data:`BELOW` (a possible
  defect, such as a flipped label). A flag starts an investigation and refuses
  nothing. Fewer than :data:`MIN_DRAWS` draws are read and marked
  :data:`WEAK`; one draw has no spread and is :data:`NOT_READ`.
- :func:`read_family` -- every control reading of one experiment read
  together, each at :data:`FAMILY_LEVEL` / *m* (Bonferroni), *m* the readings
  it tests (:func:`family_size`), so the experiment's chance of flagging any
  of them when none is off chance stays at most :data:`FAMILY_LEVEL` however
  many controls and scored subsets it reads. One experiment with one control
  under ``single_split`` reads it on ``task_select`` and ``task_evaluate``:
  *m* = 2, each at 2.5 %. Under ``nested_cv`` it is read once: *m* = 1, 5 %.
- :func:`permutation_p_value` -- the original rung's (k + 1) / (B + 1), k the
  draws whose AUROC reaches the original's (Ojala and Garriga, 2010), a draw
  within ``models.schema.SCORE_TIE_TOLERANCE`` of it included, so an exact tie
  stored as two floats is counted (``models.schema.scores_tie``). It cannot
  fall below 1 / (B + 1), 0.048 at 20 draws and 0.010 at 99, so a p-value that is
  reported comes from at least :data:`REPORT_MIN_DRAWS` draws.

Arithmetic on numbers only, and the one phrase that states a reading's level
(:func:`level_words`): ``riseup.experiments.pipeline.read_controls`` takes the
draws from leaderboard (b) and records both readings. The family level, how it
is shared among an experiment's readings, the minimum number of draws and the
marks are defined here once.
"""

from __future__ import annotations

import math
import typing as t

import numpy as np

from riseup.models import schema

__all__ = [
    "ABOVE",
    "BELOW",
    "CHANCE",
    "FAMILY_LEVEL",
    "MIN_DRAWS",
    "NOT_READ",
    "REPORT_MIN_DRAWS",
    "WEAK",
    "family_size",
    "level_words",
    "percent",
    "permutation_p_value",
    "read_draws",
    "read_family",
    "reading_level",
]

#: A permutation control's expected AUROC: its labels carry nothing.
CHANCE: float = 0.5

#: An experiment's level over its control readings: its chance of flagging any of them when no control is off
#: chance. Shared equally among the readings it tests (:func:`reading_level`), each two-sided, half in each tail.
FAMILY_LEVEL: float = 0.05

#: A control of fewer draws is still read, and its reading marked :data:`WEAK`.
MIN_DRAWS: int = 20

#: The draws a permutation p-value that is reported comes from, at least: with fewer it cannot fall below
#: 1 / (B + 1) = 0.01. Guidance, read by the console line; nothing is refused for it.
REPORT_MIN_DRAWS: int = 99

#: The mark of a reading of 2 to ``MIN_DRAWS`` - 1 draws.
WEAK: str = f"weak: fewer than {MIN_DRAWS} draws"

#: The mark of a control of one draw, which is never flagged: one draw has no spread.
NOT_READ: str = "not read: one draw has no spread"

#: The side of a flagged mean: above chance (a possible leak) or below it (a possible defect).
ABOVE: str = "above"
BELOW: str = "below"


def _values(values: t.Iterable[float]) -> np.ndarray:
    array = np.asarray(list(values), dtype="float64")
    if array.size == 0:
        raise ValueError("no draw to read: a permutation control is read on at least one draw")
    if not np.isfinite(array).all():
        raise ValueError(f"{int((~np.isfinite(array)).sum())} draw(s) have no value to read")
    return array


def family_size(draw_counts: t.Iterable[int]) -> int:
    """*m*: how many of an experiment's control readings are tested, those of two draws or more.

    A reading of one draw has no spread, so it is not read (:data:`NOT_READ`),
    tests nothing and takes no share of :data:`FAMILY_LEVEL`.

    Parameters
    ----------
    draw_counts : iterable of int
        Each reading's number of draws, one per (control, scored subset).
    """
    return sum(1 for n in draw_counts if int(n) > 1)


def reading_level(family_size: int) -> float:
    """The two-sided level each of an experiment's *m* tested readings is read at: :data:`FAMILY_LEVEL` / *m*.

    Bonferroni: *m* tests at FAMILY_LEVEL / *m* each flag any of them by
    chance with probability at most FAMILY_LEVEL, whatever their dependence.

    Raises
    ------
    ValueError
        ``family_size`` below 1: a tested reading belongs to a family of at least itself.
    """
    if int(family_size) < 1:
        raise ValueError(f"a tested reading belongs to a family of at least one reading, got {family_size}")
    return FAMILY_LEVEL / int(family_size)


def percent(level: float) -> str:
    """A level as a percentage to three significant figures: 0.05 is ``5 %``, 0.025 ``2.5 %``, 0.05 / 3 ``1.67 %``."""
    return f"{float(level) * 100:.3g} %"


def level_words(reading: t.Mapping[str, t.Any]) -> str:
    """A tested reading's level and the rule behind it, in words: ``2.5 %: 5 % over the experiment's 2 readings``.

    With one tested reading, ``5 %: the experiment's one reading``. Reads the
    reading's ``level``, ``family_level`` and ``family_size``
    (:func:`read_draws`).
    """
    m = int(reading["family_size"])
    rule = ("the experiment's one reading" if m == 1 else
            f"{percent(reading['family_level'])} over the experiment's {m} readings")
    return f"{percent(reading['level'])}: {rule}"


def read_family(readings: t.Sequence[t.Iterable[float]], *, chance: float = CHANCE) -> list[dict[str, t.Any]]:
    """Every control reading of one experiment, each read by :func:`read_draws` at :data:`FAMILY_LEVEL` / *m*.

    Parameters
    ----------
    readings : sequence of iterable of float
        One entry per reading the experiment makes (each control on each
        scored subset): that reading's draws, one metric per seed.
    chance : float
        The control metric's chance value (``Metric.chance``): :data:`CHANCE`,
        0.5, for AUROC and concordance; 0 for the adjusted mutual information
        a clustering's control is read on.

    Returns
    -------
    list of dict
        :func:`read_draws`'s reading of each entry, in order, *m* being
        :func:`family_size` of their numbers of draws.

    Raises
    ------
    ValueError
        An entry with no draw, or a draw with no finite value.
    """
    arrays = [_values(values) for values in readings]
    m = family_size(int(a.size) for a in arrays)
    return [read_draws(a, family_size=m, chance=chance) for a in arrays]


def read_draws(values: t.Iterable[float], *, family_size: int, chance: float = CHANCE) -> dict[str, t.Any]:
    """A permutation control's draws read together: their mean against chance, two-sided at FAMILY_LEVEL / *m*.

    Parameters
    ----------
    values : iterable of float
        Each draw's control metric (the headline AUROC on a binary task), one per seed.
    family_size : int
        *m*, the readings its experiment tests (:func:`family_size`), this one
        among them when it has two draws or more. No default: it decides the
        level the reading is tested at (:func:`reading_level`).
    chance : float
        The value the draws centre on when the targets carry nothing: the
        control metric's ``Metric.chance``. :data:`CHANCE` (0.5) by default,
        the value every control kept before the clustering task; a reading
        against another chance records it (``chance``).

    Returns
    -------
    dict
        ``n_draws``; ``mean``; ``sd`` (with one degree of freedom fewer than the
        draws); ``t`` (the mean's distance from ``chance`` over ``sd`` / √B);
        ``df`` (B - 1); ``t_critical`` (Student's t quantile at 1 - level / 2);
        ``level`` (the two-sided level this reading is tested at,
        :data:`FAMILY_LEVEL` / ``family_size``); ``family_level``
        (:data:`FAMILY_LEVEL`) and ``family_size`` (*m*), the rule it comes
        from; ``flagged`` (``|t|`` beyond ``t_critical``); ``side``
        (:data:`ABOVE`, :data:`BELOW`, or ``None`` when not flagged); ``mark``
        (:data:`WEAK` under :data:`MIN_DRAWS` draws, :data:`NOT_READ` for one,
        else ``None``). One draw gives ``None`` for every statistic of the
        spread and for ``level`` (it tests nothing), and is never flagged.
        Draws that are all equal have no spread: ``sd`` 0, ``t`` ``None``,
        flagged when their mean is not chance (beyond floating-point rounding,
        ``math.isclose``).

    Raises
    ------
    ValueError
        No draw, or a draw with no finite value; a reading of two draws or more
        with ``family_size`` below 1.
    """
    from scipy import stats

    draws = _values(values)
    n = int(draws.size)
    mean = float(draws.mean())
    reading: dict[str, t.Any] = {"n_draws": n, "mean": mean, "sd": None, "t": None, "df": None,
                                 "t_critical": None, "level": None, "family_level": FAMILY_LEVEL,
                                 "family_size": int(family_size), "flagged": False, "side": None, "mark": NOT_READ}
    if chance != CHANCE:
        # Recorded only off the default, so every control reading made before the clustering task keeps its form.
        reading["chance"] = float(chance)
    if n == 1:
        return reading
    df = n - 1
    level = reading_level(family_size)
    critical = float(stats.t.ppf(1.0 - level / 2.0, df))
    shift = mean - chance
    if draws.max() == draws.min():
        # No spread to divide by: identical draws are flagged when their mean is off chance by more than
        # floating-point rounding (math.isclose's default relative tolerance, 1e-9; an absolute 1e-12 at chance 0).
        sd, t_value, flagged = 0.0, None, not math.isclose(mean, chance, abs_tol=1e-12)
    else:
        sd = float(draws.std(ddof=1))
        t_value = shift / (sd / math.sqrt(n))
        flagged = abs(t_value) > critical
    return {**reading, "sd": sd, "t": t_value, "df": df, "t_critical": critical, "level": level,
            "flagged": bool(flagged),
            "side": (ABOVE if shift > 0 else BELOW) if flagged else None,
            "mark": WEAK if n < MIN_DRAWS else None}


def permutation_p_value(observed: float, draws: t.Iterable[float]) -> dict[str, t.Any]:
    """The original rung's permutation p-value from its control's draws: (k + 1) / (B + 1).

    Parameters
    ----------
    observed : float
        The original rung's metric (its headline AUROC).
    draws : iterable of float
        The control's draws of the same metric, one per seed.

    Returns
    -------
    dict
        ``n_draws`` (B), ``n_reaching`` (k: the draws at or above ``observed``,
        a draw that ties it within ``models.schema.SCORE_TIE_TOLERANCE``
        included: the same exact score can be stored as two floats a unit in
        the last place apart),
        ``p_value`` ((k + 1) / (B + 1)) and ``p_floor`` (1 / (B + 1), the
        smallest p-value B draws can give).

    Raises
    ------
    ValueError
        ``observed`` not finite, no draw, or a draw with no finite value.
    """
    if not math.isfinite(float(observed)):
        raise ValueError("the original rung has no value to compare its control's draws with")
    values = _values(draws)
    n = int(values.size)
    k = int(((values >= float(observed)) | schema.scores_tie(values, float(observed))).sum())
    return {"n_draws": n, "n_reaching": k, "p_value": (k + 1) / (n + 1), "p_floor": 1 / (n + 1)}
