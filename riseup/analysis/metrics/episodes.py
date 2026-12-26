"""The episode metrics: what a true positive is when the target is the start of an episode.

Online novelty detection is judged on **starts** and **cold days**, not on units
(``analysis/__init__``: "what a true positive is when episode boundaries are fuzzy" lands here). The
rules:

- **A start's hot days** are the days of its hot window on which the detector is ready, as the labels
  give them (the task's hot units, grouped by start, before the record): they need not be consecutive.
  A start is **hit** when the detector is in alarm on at least one of them, whenever that alarm began;
  the **hit rate** is the share of scored starts hit.
- **A pair** is a scored start and one of its matched controls; the control's **pseudo-episode** is the
  dates of the case's hot days, on the control's record. A **chance hit** is an alarm there, by the rule
  of a hit. A start's chance is the mean of its controls' chance hits; the **chance reference** is the
  mean over the starts with a control (a start kept without one counts in the hit rate only). The
  **improvement over chance** is the mean of ``hit − chance`` over the starts holding a control (the hit
  rate of the paired starts less the chance reference): the primary measure, and the selection target. The
  hit rate is reported over every scored start and over the paired ones.
- **A false alarm** is a run of consecutive days in alarm, any day without an alarm (a day with no score
  included) ending it, that holds at least one cold day; it is dated by its first cold day
  (:func:`alarm_runs`, the one definition). The **false alarms per person-year** are the false alarms
  on a population's cold days over the years those days add up to (365.25 days a year), every cold day
  in the denominator, with data or without. The **time in warning** is the share of the cold days
  spent in alarm, pooled.
- **The random-alarm check** (:func:`chance_random`): the chance level of one-day alarms at random times
  at the controls' rate *λ*, with the detectors' quiet period *q*: a start of *d* hot days is hit with
  probability ``λ d / 365.25`` where ``d ≤ q`` (at most one alarm falls in it), and ``1 − e^(−μ(d − q)) / (1 +
  μ q)`` beyond, ``μ = p / (1 − p q)``, ``p = λ / 365.25`` (the renewal process of alarms with a dead time),
  averaged over the starts. Beside it, the form without a quiet period, ``1 − exp(−λ d /
  365.25)`` (:func:`chance_random_poisson`), a measures row only.
- **The within-person reference** (:func:`mantel_haenszel_ratio`): each case's share of hot days in
  alarm against the share in alarm of their own cold days on which the detector had learned for about
  as long, pooled as a Mantel-Haenszel ratio over person and band of days learned
  (``analysis.novelty.within_person``).

The registered metrics (task kind ``novelty``, family ``novelty``) take the per-start or per-person
arrays the evaluation builds, with a people-resampling draw as whole-number weights
(``analysis.bootstrap``):

- ``improvement_over_chance`` -- **the selection target**: ``y_true`` each start's chance (NaN for a
  start without a control), ``y_score`` its hit (0 or 1); the mean of ``hit − chance`` over the starts
  holding a control. It reads the scores (the evaluation calibrates its own
  threshold from them to the strict budget), greater is better.
- ``hit_rate``, ``chance_reference``, ``chance_random``, ``false_alarms_per_person_year``,
  ``time_in_warning``, ``within_person_ratio``: reported, never chosen on.
- ``lead_time_median`` -- the median lead time of the hits, a development diagnostic (out of the headline).

Pure arithmetic: the evaluation runs the alarm policy (``analysis.novelty.alarms``) and hands these
functions its counts. :func:`hit_stretches` lays out the contiguous stretches the development
diagnostics still read (``analysis.novelty.readings``); the measures read the hot days.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd

from riseup.analysis.metrics.registry import DECISIONS, SCORES, Metric, register
from riseup.models import schema

__all__ = [
    "NOT_APPLICABLE",
    "PERSON_YEAR_DAYS",
    "AlarmRuns",
    "QuietPeriodRateError",
    "alarm_runs",
    "analytic_floor_applies",
    "analytic_floor_note",
    "budget_note",
    "chance_analytic",
    "chance_random",
    "chance_random_poisson",
    "chance_reference",
    "false_alarm_rate",
    "hit_stretches",
    "improvement_over_chance",
    "REPORTED_METRICS",
    "lead_time_median",
    "mantel_haenszel_ratio",
    "sensitivity",
    "time_in_warning",
    "within_person_ratio",
]

#: Days in a person-year: the false-alarm rate's denominator unit (``models.schema.PERSON_YEAR_DAYS``, re-exported).
PERSON_YEAR_DAYS: float = schema.PERSON_YEAR_DAYS

#: How the note of an analytic floor that does not apply begins (:func:`analytic_floor_note`): what a reader of the
#: readings (the runner's printout) tests for.
NOT_APPLICABLE: str = "not applicable"

_N = (schema.NOVELTY,)
_ONE_DAY = pd.Timedelta(1, "D")


class QuietPeriodRateError(ValueError):
    """:func:`chance_random` refused at a rate of ``365.25 / q`` or more false alarms a person-year (``p q ≥ 1``):
    random alarms at least *q* days apart, with a random wait between them, cannot come that often, so the check has no
    share there. Its own class so a reader writing a row with no number catches this refusal and no other."""


def _weights(n: int, sample_weight) -> np.ndarray:
    if sample_weight is None:
        return np.ones(n)
    weights = np.asarray(sample_weight, dtype="float64")
    if weights.shape != (n,):
        raise TypeError(f"sample_weight has shape {weights.shape}, the values {n}")
    return weights


def sensitivity(y_true, y_score, *, sample_weight=None, threshold=None) -> float:
    """The weighted share of starts with a hit; ``y_score`` each start's hit (0 or 1).

    Raises
    ------
    ValueError
        No start (an empty denominator).
    """
    hits = np.asarray(y_score, dtype="float64")
    weights = _weights(len(hits), sample_weight)
    total = float(weights.sum())
    if total <= 0:
        raise ValueError("a sensitivity needs at least one scored start")
    return float((weights * hits).sum() / total)


def false_alarm_rate(y_true, y_score, *, sample_weight=None, threshold=None) -> float:
    """False alarms per person-year of cold days, pooled: ``Σ w·alarms / (Σ w·cold days / 365.25)``.

    ``y_true`` each person's cold-for-participant days, ``y_score`` their false alarms.

    Raises
    ------
    ValueError
        No cold day (an empty denominator).
    """
    days = np.asarray(y_true, dtype="float64")
    alarms = np.asarray(y_score, dtype="float64")
    weights = _weights(len(days), sample_weight)
    years = float((weights * days).sum()) / PERSON_YEAR_DAYS
    if years <= 0:
        raise ValueError("a false-alarm rate needs at least one cold day")
    return float((weights * alarms).sum() / years)


def chance_reference(y_true, y_score, *, sample_weight=None, threshold=None) -> float:
    """The chance reference: the weighted mean of each start's chance (``y_score``, the mean of its controls' chance
    hits), over the starts with a control (a start without one, NaN, adds nothing).

    Raises
    ------
    ValueError
        No start with a control.
    """
    chance = np.asarray(y_score, dtype="float64")
    weights = _weights(len(chance), sample_weight)
    paired = ~np.isnan(chance)
    total = float(weights[paired].sum())
    if total <= 0:
        raise ValueError("a chance reference needs at least one scored start with a matched control")
    return float((weights[paired] * chance[paired]).sum() / total)


def improvement_over_chance(y_true, y_score, *, sample_weight=None, threshold=None) -> float:
    """The improvement over chance (module docstring): the weighted mean of ``hit − chance`` over the starts holding a
    control; ``y_true`` each start's chance (NaN for a start kept without a control, which adds nothing
    here and counts in the hit rate), ``y_score`` its hit (0 or 1). Pair by pair: only a pair with one side hit moves it.

    Examples
    --------
    Of 20 pairs, both sides hit in 5, neither in 7, the case only in 6 and the control only in 2: (6 − 2) / 20 = 0.20,
    the hit rate 0.55 less the chance reference 0.35.

    Raises
    ------
    ValueError
        No start with a control.
    """
    chance = np.asarray(y_true, dtype="float64")
    hits = np.asarray(y_score, dtype="float64")
    weights = _weights(len(hits), sample_weight)
    paired = ~np.isnan(chance)
    total = float(weights[paired].sum())
    if total <= 0:
        raise ValueError("an improvement over chance needs at least one scored start with a matched control")
    return float((weights[paired] * (hits[paired] - chance[paired])).sum() / total)


def time_in_warning(y_true, y_score, *, sample_weight=None, threshold=None) -> float:
    """The share of the cold days spent in alarm, pooled: ``Σ w·days in alarm / Σ w·cold days``; ``y_true`` each
    person's cold days (every one, with data or without), ``y_score`` their cold days in alarm.

    Raises
    ------
    ValueError
        No cold day.
    """
    days = np.asarray(y_true, dtype="float64")
    alarmed = np.asarray(y_score, dtype="float64")
    weights = _weights(len(days), sample_weight)
    total = float((weights * days).sum())
    if total <= 0:
        raise ValueError("a time in warning needs at least one cold day")
    return float((weights * alarmed).sum() / total)


def _capped_mean(expected: np.ndarray, weights: np.ndarray, what: str) -> float:
    """The weighted mean of ``min(1, expected)``: the share of stretches hit by alarms that fall at most once in
    each, whose expected number in a stretch is ``expected`` (:func:`chance_analytic`).

    Raises
    ------
    ValueError
        No weight (no start).
    """
    total = float(weights.sum())
    if total <= 0:
        raise ValueError(f"{what} needs at least one scored start")
    return float((weights * np.minimum(1.0, expected)).sum() / total)


def _random_alarms(y_true, y_score, sample_weight) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The random-alarm check's inputs: each start's hot days *d*, its rate *λ* and its weight."""
    days = np.asarray(y_true, dtype="float64")
    rate = np.broadcast_to(np.asarray(y_score, dtype="float64"), days.shape)
    if (days < 0).any() or (rate < 0).any():
        raise ValueError("the random-alarm check takes non-negative hot days and rates")
    return days, rate, _weights(len(days), sample_weight)


def chance_random(y_true, y_score, *, quiet_period, sample_weight=None, threshold=None) -> float:
    """The random-alarm check: the share of the starts
    a detector raising one-day alarms at random times, as many a year as the detector under study, would hit, **with
    the same quiet period**: the weighted mean over the starts of each start's share, ``y_true`` its hot days *d* (all
    of them, with data or not), ``y_score`` the rate *λ* it is read at (the controls' false alarms per person-year at
    the same threshold on the same set, the same for every start) and ``quiet_period`` the detector's *q*
    (``analysis.novelty.alarms``: an alarm on day *t* holds every other off until day *t* + *q*, so
    alarms are at least *q* days apart). With ``p = λ / 365.25``, a start's share is

    - ``p d`` where ``d ≤ q``: alarms at least *q* days apart fall at most once in *d* consecutive days, so the chance
      of one is their expected number;
    - ``1 − e^(−μ (d − q)) / (1 + μ q)`` where ``d > q``, ``μ = p / (1 − p q)``: random one-day alarms with a quiet
      period form a renewal process (a Poisson process with a non-paralysable dead time), each gap *q* days plus an
      exponential wait of rate *μ*, the mean gap ``365.25 / λ``; a window placed at random sees no alarm with
      probability ``(1 / mean gap) ∫_d^∞ P(gap > x) dx``.

    The two agree at ``d = q``, both ``p q``, and every share is below 1: one formula for every start whose hot days
    are consecutive, exact for random alarms in continuous time (on whole days it moves by well under a percentage
    point). A start whose hot days fall in more than one run is given the share of *d* consecutive days too, which in
    every case computed overstates its chance level, so a detector's margin over the check is understated there
    (``analysis.novelty.measures`` counts such starts in the row's note). At ``q = 0`` the share is :func:`chance_random_poisson`'s, the form without a quiet
    period, which the measures give beside it. At a rate of ``365.25 / q`` or more a person-year (``p q ≥ 1``),
    alarms at least *q* days apart leave no random wait, so the check is refused (:class:`QuietPeriodRateError`),
    never clipped: a detector that
    keeps its quiet period raises at most ``⌈T / q⌉`` alarms in *T* days, so a measured rate reaches it only through
    the edges of runs of cold days, short ones above all (``analysis.novelty.measures`` then writes the row with no
    number, the refusal as its note).

    Not in the registry's plain form: ``quiet_period`` is required, with no default, since it decides the value;
    ``analysis.novelty.measures`` is where it is read, at the detector's own quiet period.

    Examples
    --------
    The hot window as long as the quiet period: d = q = 50, λ = 2 and 3: 0.2738 and 0.4107. A longer window: d = 100,
    q = 50, λ = 2 and 3: 0.5019 and 0.7064.

    Raises
    ------
    QuietPeriodRateError
        A rate of at least ``365.25 / q``.
    ValueError
        No start, or a negative rate, hot-day count or quiet period.
    """
    days, rate, weights = _random_alarms(y_true, y_score, sample_weight)
    q = float(quiet_period)
    if not q >= 0:
        raise ValueError(f"the random-alarm check takes a non-negative quiet period, got {quiet_period!r}")
    p = rate / PERSON_YEAR_DAYS
    if (p * q >= 1).any():
        raise QuietPeriodRateError(
            f"the random-alarm check needs a rate below 365.25 / q = {PERSON_YEAR_DAYS / q:.2f} false alarms a "
            f"person-year at a quiet period of q = {q:g} days, got {float(rate.max()):g}: alarms at least q days apart "
            "leave no random wait at that rate")
    total = float(weights.sum())
    if total <= 0:
        raise ValueError("the random-alarm check needs at least one scored start")
    mu = p / (1.0 - p * q)
    beyond = np.maximum(days - q, 0.0)
    renewal = (mu * q - np.expm1(-mu * beyond)) / (1.0 + mu * q)
    share = np.where(days > q, renewal, p * days)
    return float((weights * share).sum() / total)


def chance_random_poisson(y_true, y_score, *, sample_weight=None, threshold=None) -> float:
    """The random-alarm check **without a quiet period**: the weighted mean over the
    starts of ``1 − exp(−λ d / 365.25)``, the chance of at least one of independent one-day alarms arriving at a
    constant rate *λ* on a start's *d* hot days (a Poisson process), ``y_true`` and ``y_score`` as
    :func:`chance_random`'s. A measures row beside the check, not a registered metric (the
    ``hit_rate_paired`` precedent), so the specs and their ids do not name it.

    Examples
    --------
    d = 50, λ = 2 and 3: 0.2395 and 0.3368.

    Raises
    ------
    ValueError
        No start, or a negative rate or hot-day count.
    """
    days, rate, weights = _random_alarms(y_true, y_score, sample_weight)
    expected = rate * days / PERSON_YEAR_DAYS
    total = float(weights.sum())
    if total <= 0:
        raise ValueError("the random-alarm check needs at least one scored start")
    return float((weights * -np.expm1(-expected)).sum() / total)


def mantel_haenszel_ratio(a, n1, b, n0, *, sample_weight=None) -> float:
    """The within-person reference: per stratum (one case's days in one band of days learned,
    ``analysis.novelty.within_person``), ``a`` of ``n1`` hot days in alarm and ``b`` of ``n0`` cold days in alarm,
    ``N = n1 + n0``; the ratio ``Σ w·a·n0/N ÷ Σ w·b·n1/N``, the Mantel-Haenszel estimator of a ratio of proportions
    pooled over the strata. A stratum without a cold day (or without a hot day) adds nothing to either sum.

    Examples
    --------
    One stratum with 9 of 90 hot and 9 of 900 cold, another with 0 of 45 and 3 of 300: 8.182 / 1.209 = 6.77.

    Raises
    ------
    ValueError
        A denominator of 0 (no stratum with a cold day in alarm and a hot day).
    """
    a, n1, b, n0 = (np.asarray(v, dtype="float64") for v in (a, n1, b, n0))
    weights = _weights(len(a), sample_weight)
    total = n1 + n0
    keep = (n1 > 0) & (n0 > 0)
    num = float((weights[keep] * a[keep] * n0[keep] / total[keep]).sum())
    den = float((weights[keep] * b[keep] * n1[keep] / total[keep]).sum())
    if den <= 0:
        raise ValueError("a Mantel-Haenszel ratio needs a hot day and a cold day in alarm in one stratum")
    return num / den


def within_person_ratio(y_true, y_score, *, sample_weight=None, threshold=None) -> float:
    """:func:`mantel_haenszel_ratio` in the registry's form: ``y_true`` ``(strata, 2)`` each stratum's hot and cold
    days (``n1``, ``n0``), ``y_score`` ``(strata, 2)`` those in alarm (``a``, ``b``)."""
    days = np.asarray(y_true, dtype="float64").reshape(-1, 2)
    alarmed = np.asarray(y_score, dtype="float64").reshape(-1, 2)
    return mantel_haenszel_ratio(alarmed[:, 0], days[:, 0], alarmed[:, 1], days[:, 1], sample_weight=sample_weight)


@dataclasses.dataclass(frozen=True)
class AlarmRuns:
    """What :func:`alarm_runs` counted: per person, the false alarms (``counted``); per false alarm, its person's row
    and its date's column (``rows``, ``cols``: the run's first cold day), in row then column order."""

    counted: np.ndarray
    rows: np.ndarray
    cols: np.ndarray


def alarm_runs(alarm: np.ndarray, cold: np.ndarray) -> AlarmRuns:
    """The false alarms of an alarm grid (module docstring): **the one definition of the count**.

    A run is a maximal stretch of consecutive in-alarm columns of one row; any column not in alarm (a day without a
    score included) ends it. A run counts once when any of its days is cold, and is dated by its first cold day. The
    rule has no parameter.

    Parameters
    ----------
    alarm, cold : numpy.ndarray
        ``(P, T)`` bool: the days in alarm; the days cold for the person.

    Examples
    --------
    In alarm on columns 3, 4, 5, all cold: one false alarm dated 3. In alarm on 3, 4 and 6: two. A run over 1-4 whose
    cold days are 1 and 2 only: one, dated 1; a run over 3-4 with no cold day: none.
    """
    alarm = np.asarray(alarm, dtype=bool)
    cold = np.asarray(cold, dtype=bool)
    if alarm.shape != cold.shape or alarm.ndim != 2:
        raise ValueError(f"alarm and cold are one (P, T) grid each, got {alarm.shape} and {cold.shape}")
    n_people, n_days = alarm.shape
    padded = np.zeros((n_people, n_days + 1), dtype=bool)
    padded[:, 1:] = alarm
    starts = alarm & ~padded[:, :-1]                     # the first day of each run
    run_id = np.cumsum(starts.ravel()).reshape(alarm.shape) - 1   # each in-alarm day's run, row-major
    hot = alarm & cold
    if not hot.any():
        return AlarmRuns(counted=np.zeros(n_people, dtype="int64"), rows=np.zeros(0, dtype="int64"),
                         cols=np.zeros(0, dtype="int64"))
    ids = run_id[hot]
    rows, cols = np.nonzero(hot)                         # row-major, so a run's first cold day comes first
    first = np.r_[True, ids[1:] != ids[:-1]]
    rows, cols = rows[first], cols[first]
    counted = np.bincount(rows, minlength=n_people).astype("int64")
    return AlarmRuns(counted=counted, rows=rows.astype("int64"), cols=cols.astype("int64"))


def lead_time_median(y_true, y_score, *, sample_weight=None, threshold=None) -> float:
    """The median lead time of the hits, in days; ``y_score`` each hit's lead, whole-number weights repeating it.

    Raises
    ------
    ValueError
        No hit.
    """
    leads = np.asarray(y_score, dtype="float64")
    weights = _weights(len(leads), sample_weight)
    if not np.all(weights == np.round(weights)):
        raise TypeError("lead_time_median takes whole-number weights (a draw of people)")
    repeated = np.repeat(leads, weights.astype("int64"))
    if repeated.size == 0:
        raise ValueError("a median lead time needs at least one hit")
    return float(np.median(repeated))


def chance_analytic(chances: np.ndarray, daily_rate: float, *, sample_weight=None) -> float:
    """Floor (a): the mean over starts of ``min(1, p · L)``, a random alarm at the detector's rate
    (weighted by ``sample_weight`` where given, one per start; :func:`_capped_mean`).

    ``L`` is each start's chances to alarm -- the windows of its stretch an alarm could fall on (the novelty
    readings pass its scored, non-frozen windows) -- and ``p`` the alarms' rate over such windows, so a day the
    detector cannot alarm on is no chance for the random alarm either.

    **Why ``min(1, p · L)``**: after an alarm the quiet period *R* holds every other
    alarm off for *R* days (``analysis.novelty.alarms``), so a stretch of at most *R* calendar days holds at most one
    alarm, and the chance that it holds one is the expected number of alarms in it, ``p · L``. The independent-days
    form ``1 − (1 − p)^L`` understates it by about ``(p · L)² / 2`` (0.014 at one alarm a year over 60 days). The form
    is exact only where :func:`analytic_floor_applies`; the readings write no number elsewhere.

    Examples
    --------
    At ``p = 0.1``, stretches of 1, 2 and 0 chances give ``(0.1 + 0.2 + 0) / 3``; a stretch of 20 gives 1.
    """
    days = np.asarray(chances, dtype="float64")
    if days.size == 0:
        raise ValueError("a chance floor needs at least one scored start")
    p = float(np.clip(daily_rate, 0.0, 1.0))
    return _capped_mean(p * days, _weights(len(days), sample_weight), "a chance floor")


def _longest(stretch_days: np.ndarray) -> int:
    """The longest stretch, in calendar days, among those not emptied (0 days: a stretch a record emptied, or one a
    lead leaves nothing of, holds no alarm and decides nothing); 0 when every stretch is empty."""
    days = np.asarray(stretch_days, dtype="int64")
    days = days[days > 0]
    return int(days.max()) if days.size else 0


def analytic_floor_applies(stretch_days: np.ndarray, quiet_period: int) -> bool:
    """Whether floor (a) is exact for these starts: every start's stretch, in calendar days at the lead read, is
    at most the quiet period *R*, so no stretch can hold two alarms (:func:`chance_analytic`). The longest is
    taken over the stretches not emptied (``stretch_days`` 0); true for no start, or none left.

    The calendar length decides it, not the scored windows: two alarms *R* days apart fit in any stretch longer than
    *R* days, scored or not between them.
    """
    return _longest(stretch_days) <= int(quiet_period)


def analytic_floor_note(stretch_days: np.ndarray, quiet_period: int) -> str | None:
    """What a reading says in place of an analytic floor that does not apply (:func:`analytic_floor_applies`), or
    ``None`` where it applies: the one wording of the not-applicable row (``analysis.novelty.readings``)."""
    if analytic_floor_applies(stretch_days, quiet_period):
        return None
    longest = _longest(stretch_days)
    return (f"{NOT_APPLICABLE}: a stretch longer than the quiet period (R = {int(quiet_period)} < {longest} days) can "
            "hold two alarms; read chance_time_shift (floor b)")


def budget_note(budget: float, quiet_period: int) -> str | None:
    """What a reading at a false-alarm budget says when the quiet period puts the budget out of reach, or ``None``.

    After an alarm none fires for *R* days (``analysis.novelty.alarms``), so a detector raises at most one alarm every
    *R* days: at most ``365.25 / R`` a person-year over a long run of cold days (about 6 at *R* = 60). A budget above that
    is met by every candidate threshold, so the calibration's smallest candidate is chosen
    (``analysis.novelty.calibrate.threshold_at``) and the rows read the detector alarming as often as *R* lets it:
    unreachable by construction, not a failure of the detector.
    """
    ceiling = PERSON_YEAR_DAYS / int(quiet_period)
    if float(budget) <= ceiling:
        return None
    return (f"unreachable by construction: at R = {int(quiet_period)} a detector raises at most 365.25 / R = "
            f"{ceiling:.2f} alarms a cold person-year, below this budget of {float(budget):g}, so every candidate "
            "meets it and these rows read the smallest; not a failure")


def hit_stretches(starts: pd.DataFrame, known: pd.DataFrame | None) -> pd.DataFrame:
    """Each start's hit stretch and late window, the contiguous stretches the development diagnostics read.

    The **hit stretch** is the ``hot_pre`` days before the anchor, ``anchor − hot_pre`` to ``anchor − 1``; a day
    the episode became known inside it (``known``) cuts it short, to end the day before the earliest such day, and
    may leave it empty. The **late window** runs from the anchor, or from that day where one cut the stretch, to
    ``anchor + hot_post``.

    Parameters
    ----------
    starts : pandas.DataFrame
        ``participant_id``, ``anchor``, ``hot_pre``, ``hot_post`` (a state task's hot units).
    known : pandas.DataFrame or None
        The ``anchors`` events labelling's rows (``participant_id``, ``label_start``): the days an episode
        became known.

    Returns
    -------
    pandas.DataFrame
        ``starts`` with ``stretch_start``, ``stretch_end`` (both in; ``stretch_end < stretch_start`` for a
        stretch a record emptied), ``late_start``, ``late_end``, ``shortened`` (a record ended it early),
        ``stretch_days`` (0 when emptied).
    """
    pid = schema.CV_GROUP_KEY
    out = starts.reset_index(drop=True).copy()
    anchor = pd.to_datetime(out["anchor"])
    pre = pd.to_timedelta(out["hot_pre"].astype("int64"), unit="D")
    post = pd.to_timedelta(out["hot_post"].astype("int64"), unit="D")
    first = anchor - pre
    last = anchor - _ONE_DAY
    cut = pd.Series(pd.NaT, index=out.index, dtype="datetime64[ns]")
    if known is not None and len(known) and len(out):
        events = pd.DataFrame({pid: known[pid].astype(str).to_numpy(),
                               "_known": pd.to_datetime(known["label_start"]).to_numpy()})
        pairs = pd.DataFrame({pid: out[pid].astype(str).to_numpy(), "_row": out.index, "_first": first,
                              "_last": last}).merge(events, on=pid, how="inner")
        inside = pairs.loc[(pairs["_known"] >= pairs["_first"]) & (pairs["_known"] <= pairs["_last"])]
        if len(inside):
            earliest = inside.groupby("_row")["_known"].min()
            cut.loc[earliest.index] = earliest.to_numpy()
    shortened = cut.notna()
    end = last.where(~shortened, cut - _ONE_DAY)
    out["stretch_start"] = first.to_numpy()
    out["stretch_end"] = end.to_numpy()
    out["late_start"] = anchor.where(~shortened, cut).to_numpy()
    out["late_end"] = (anchor + post).to_numpy()
    out["shortened"] = shortened.to_numpy()
    out["stretch_days"] = ((end - first) / _ONE_DAY + 1).clip(lower=0).astype("int64").to_numpy()
    return out


_NOVELTY = "novelty"

#: The episode metrics an evaluation reports, the selection target first.
REPORTED_METRICS: tuple[str, ...] = ("improvement_over_chance", "hit_rate", "chance_reference", "chance_random",
                                     "false_alarms_per_person_year", "time_in_warning", "within_person_ratio")

for _metric in (
    Metric("improvement_over_chance", _N, False, False, improvement_over_chance, reads=SCORES, family=_NOVELTY,
           description="the hit rate less the chance reference (each start's matched controls' chance hits on the "
                       "same dates), at the threshold calibrated to the strict budget on the development set: the "
                       "primary measure and the selection target"),
    Metric("hit_rate", _N, False, False, sensitivity, reads=DECISIONS, family=_NOVELTY, selectable=False,
           description="the share of scored starts in alarm on at least one of their hot days"),
    Metric("chance_reference", _N, False, False, chance_reference, reads=DECISIONS, family=_NOVELTY,
           greater_is_better=None, selectable=False,
           description="the share of pseudo-episodes hit (each start's mean over its matched controls), over the "
                       "starts with a control"),
    Metric("chance_random", _N, False, False, chance_random, reads=DECISIONS, family=_NOVELTY,
           greater_is_better=None, selectable=False,
           description="the random-alarm check with the detectors' quiet period q: rate * hot days / 365.25 where "
                       "the hot days are at most q, the renewal share of alarms with a dead time of q days beyond, "
                       "averaged over the starts, at the controls' false alarms per person-year"),
    Metric("false_alarms_per_person_year", _N, False, False, false_alarm_rate, reads=DECISIONS, family=_NOVELTY,
           greater_is_better=False, selectable=False,
           description="runs of alarm days holding a cold day, on a population's cold days, per person-year of "
                       "those days (every cold day counted), pooled"),
    Metric("time_in_warning", _N, False, False, time_in_warning, reads=DECISIONS, family=_NOVELTY,
           greater_is_better=False, selectable=False,
           description="the share of a population's cold days spent in alarm, pooled"),
    Metric("within_person_ratio", _N, False, False, within_person_ratio, reads=DECISIONS, family=_NOVELTY,
           selectable=False,
           description="the Mantel-Haenszel ratio, stratified by case and band of days learned, of the share of hot "
                       "days in alarm to the share of cold days in alarm"),
    Metric("lead_time_median", _N, False, False, lead_time_median, reads=DECISIONS, family=_NOVELTY,
           selectable=False,
           description="a development diagnostic: the median, over hits, of the anchor minus the first alarm in "
                       "the stretch, in days"),
):
    register(_metric)
