"""The alarm policies: decision rules that turn a person's stored daily scores into alarm days.

A detector's round writes each day's scores (``models.novelty``); an **alarm policy** reads them back
and decides on which days an alarm fires. The policies are decision rules, as a threshold is
(``analysis.thresholds``), so they live in ``analysis``, read stored scores and change none: searching
the alarm settings never re-runs a scorer. Six, every setting but the last threshold fixed a
priori:

- ``threshold``: an alarm on a day whose daily score is at or above the threshold;
- ``k_of_n``: an alarm on a scored day when at least *k* of the last *n* calendar days, that
  day included, have a daily score at or above the threshold; a day with no score counts as not
  anomalous;
- ``cusum``: ``C_t = max(0, C_{t-1} + z_t − reference)``, an alarm when ``C_t`` reaches the
  threshold ``h``;
- ``ewma``: ``E_t = λ z_t + (1 − λ) E_{t-1}``, an alarm when ``E_t`` reaches ``h``;
- ``domain_cusum`` and ``domain_ewma``, the **per-domain accumulators**: one
  CUSUM or EWMA per domain *d* of the round, on ``z_{d,t} = Φ⁻¹(domain.<d> on day t)`` (the domain's
  directional re-ranked score), and the policy's statistic the **sum of the top r** of the
  per-domain statistics, ``r`` (1 or 2) a field of the policy (Liu, Mei & Shi 2015); an alarm when it
  reaches ``h``. Accumulating per domain and combining after does not dilute a change confined to one
  domain, which the daily score's mean of the top *M* domains does (Mei 2010).

``threshold`` and ``k_of_n`` read the daily score (``daily.m<M>``), ``cusum`` and ``ewma`` its ``z``
(``z.m<M>``, Φ⁻¹ of the daily score re-ranked in its own history). The domain policies read the
``domain.<d>`` outputs of the round's ``feature_scores`` (laid out by ``analysis.novelty.layout.outputs_for``),
and run at *M* = 1 only: ``daily.m1`` marks their scored days (a window the detector scored, with at least one
domain present), and ``r`` is how many domains they combine (``calibrate.Downstream.configurations``).

Every statistic **restarts at zero after an alarm** (each per-domain one, for the domain policies), and
at each **burn-in** (a burn-in window: the detector started, or restarted after being dormant), and **carries
over a day with no score** (a domain policy's per-domain statistic, a day with no value for its domain).

**A dormant day has no score** for any policy. A detector can raise an alarm only when it is ready
(``models.novelty.scorer.window_states``), and a stream round still stores, for diagnostics, the scores of the
dormant windows after a record of the condition, marked ``frozen`` 1. :func:`day_series`, which every reader of a
round's scores goes through (the calibration, the measures, the curve, the development readings, a kept detector),
is the one place that withholds them: on a day marked ``frozen`` every score it lays out is missing, so no policy
accumulates it, counts it among *k* of *n*, or fires on it, and no reading counts it as a scored day. It refuses
rows that do not say which days are dormant.
After an alarm on day *t* the **quiet period** *R* (the spec's ``quiet_period_days``:
part of the detector, never the labelling's hot window) holds every other alarm off
until day *t* + *R*, so consecutive alarms are at least *R* days apart and one illness does not draw a
string of alarms.

Every policy **fires only on a scored day**: a day with no score has nothing to judge, so no alarm
falls on it, even when the quiet period ends there with *k* of ``k_of_n``'s last *n* days over
the threshold, or a domain policy's carried statistics over ``h``. The readings' chance floors and the
time-shift surrogate (``analysis.novelty.readings``) draw their alarms from the scored windows
(:meth:`AlarmPolicy.statistic`'s output present), so an alarm on any other day is one neither floor
could produce.

The days are each person's calendar days from their first scored window on, columns of a
:class:`DaySeries`. :func:`run_policy` steps through the days once for every threshold of a grid at
once -- the state is one number per person and threshold (one per domain, for a domain policy) -- and
returns what the evaluation needs, counted apart from the stepping (the evaluation's rule, the same for every
policy): the false alarms on the days a mask marks (the cold days), each a run of consecutive alarm days
(``metrics.episodes.alarm_runs``), and, per window of days (a start's hot days, a pseudo-episode), the first
alarm in it.
:func:`alarm_days` gives one threshold's alarm days. Pure: no I/O, imports nothing of ``models`` but its
contract (the score tables' output names, ``models.schema.SCORE_OUTPUTS`` and its helpers).
"""

from __future__ import annotations

import dataclasses
import typing as t

import numpy as np
import pandas as pd
from scipy.special import ndtri

from riseup.models import schema as models_schema
from riseup.preprocessing import schema

__all__ = [
    "BLOCK_PEOPLE",
    "DOMAIN_POLICIES",
    "DOMAIN_R",
    "DORMANT_OUTPUT",
    "POLICIES",
    "STATE_OUTPUTS",
    "AlarmPolicy",
    "DaySeries",
    "MAX_CELLS",
    "PolicyRun",
    "alarm_days",
    "block_people",
    "check_domains",
    "day_series",
    "domain_outputs",
    "free_statistic",
    "free_values",
    "parse_policy",
    "run_policy",
]

#: The policies, the per-domain accumulators included, as an experiment's ``alarm_policies`` name them.
POLICIES: tuple[str, ...] = ("threshold", "k_of_n", "cusum", "ewma", "domain_cusum", "domain_ewma")
#: The per-domain accumulators (module docstring): one statistic per domain, the policy's the sum of the top ``r``.
DOMAIN_POLICIES: tuple[str, ...] = ("domain_cusum", "domain_ewma")
#: The values a domain policy's ``r`` takes: how many of the per-domain statistics it sums (as ``top_m``'s *M*).
DOMAIN_R: tuple[int, ...] = (1, 2)

#: The output marking a dormant window (1) on every eligible window a stream round writes (module docstring).
DORMANT_OUTPUT: str = "frozen"
#: The outputs that are a window's flags, not its scores: laid out as stored, on a dormant day too.
STATE_OUTPUTS: tuple[str, ...] = ("joined", DORMANT_OUTPUT, models_schema.BURN_IN_OUTPUT)

#: Each policy's fields beside ``policy``, all required.
_FIELDS: dict[str, tuple[str, ...]] = {"threshold": (), "k_of_n": ("k", "n"), "cusum": ("reference",),
                                       "ewma": ("lambda",), "domain_cusum": ("reference", "r"),
                                       "domain_ewma": ("lambda", "r")}


@dataclasses.dataclass(frozen=True)
class AlarmPolicy:
    """One alarm policy at its fixed settings (module docstring); the threshold is calibrated, never here.

    Attributes
    ----------
    policy : str
        One of :data:`POLICIES`.
    k, n : int or None
        ``k_of_n``'s count and calendar window.
    reference : float or None
        ``cusum``'s and ``domain_cusum``'s reference value subtracted each day.
    lam : float or None
        ``ewma``'s and ``domain_ewma``'s smoothing weight, in (0, 1].
    r : int or None
        A domain policy's number of per-domain statistics summed, one of :data:`DOMAIN_R`.
    """

    policy: str
    k: int | None = None
    n: int | None = None
    reference: float | None = None
    lam: float | None = None
    r: int | None = None

    @property
    def reads_z(self) -> bool:
        """Whether the policy accumulates ``z`` (CUSUM, EWMA) rather than thresholding the daily score."""
        return self.policy in ("cusum", "ewma")

    @property
    def per_domain(self) -> bool:
        """Whether the policy accumulates one statistic per domain (``domain_cusum``, ``domain_ewma``)."""
        return self.policy in DOMAIN_POLICIES

    @property
    def accumulates(self) -> bool:
        """Whether the policy's statistic is accumulated over days (CUSUM or EWMA, combined or per domain)."""
        return self.reads_z or self.per_domain

    def statistic(self, m: int) -> str:
        """The scores output the policy reads at *M* = ``m``, whose presence marks a scored day: ``daily.m<m>`` or
        ``z.m<m>``; a domain policy's is ``daily.m1`` (it runs at *M* = 1, reading the domains beside it)."""
        return models_schema.z_output(m) if self.reads_z else models_schema.daily_output(m)

    def record(self) -> dict[str, t.Any]:
        """The policy as an experiment spec writes it (``{"policy": ..., <its fields>}``)."""
        out: dict[str, t.Any] = {"policy": self.policy}
        if self.policy == "k_of_n":
            out.update(k=int(self.k), n=int(self.n))
        elif self.policy in ("cusum", "domain_cusum"):
            out["reference"] = float(self.reference)
        elif self.policy in ("ewma", "domain_ewma"):
            out["lambda"] = float(self.lam)
        if self.per_domain:
            out["r"] = int(self.r)
        return out

    def label(self) -> str:
        """A short readable name: ``threshold``, ``k_of_n(2,3)``, ``cusum(0.5)``, ``ewma(0.1)``,
        ``domain_cusum(0.1,r2)``, ``domain_ewma(0.05,r1)``."""
        if self.policy == "k_of_n":
            return f"k_of_n({self.k},{self.n})"
        if self.policy in ("cusum", "domain_cusum"):
            body = f"{self.reference:g}"
        elif self.policy in ("ewma", "domain_ewma"):
            body = f"{self.lam:g}"
        else:
            return self.policy
        return f"{self.policy}({body},r{self.r})" if self.per_domain else f"{self.policy}({body})"


def parse_policy(value: t.Mapping[str, t.Any]) -> AlarmPolicy:
    """An experiment's ``alarm_policies`` entry, checked: ``{"policy": ..., <its fields>}``.

    Raises
    ------
    ValueError
        An unknown policy, a missing or unknown field, a value out of range.
    """
    if not isinstance(value, t.Mapping) or value.get("policy") not in POLICIES:
        raise ValueError(f"an alarm policy is {{\"policy\": one of {list(POLICIES)}, ...}}, got {value!r}")
    name = value["policy"]
    wanted = set(_FIELDS[name])
    given = set(value) - {"policy"}
    if given != wanted:
        raise ValueError(f"alarm policy {name!r} takes exactly {sorted(wanted) or 'no field'} beside 'policy', got "
                         f"{sorted(given)}")

    def number(key: str, *, whole: bool = False) -> float:
        v = value[key]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or (whole and not isinstance(v, int)):
            raise ValueError(f"alarm policy {name!r}: {key} is a {'whole ' if whole else ''}number, got {v!r}")
        return v

    r = None
    if name in DOMAIN_POLICIES:
        r = int(number("r", whole=True))
        if r not in DOMAIN_R:
            raise ValueError(f"alarm policy {name!r}: r, the per-domain statistics summed, is one of {list(DOMAIN_R)}, "
                             f"got {r}")
    if name == "k_of_n":
        k, n = int(number("k", whole=True)), int(number("n", whole=True))
        if not 1 <= k <= n <= 16:
            raise ValueError(f"alarm policy 'k_of_n': 1 <= k <= n <= 16, got k={k}, n={n}")
        return AlarmPolicy(policy=name, k=k, n=n)
    if name in ("cusum", "domain_cusum"):
        return AlarmPolicy(policy=name, reference=float(number("reference")), r=r)
    if name in ("ewma", "domain_ewma"):
        lam = float(number("lambda"))
        if not 0 < lam <= 1:
            raise ValueError(f"alarm policy {name!r}: lambda is in (0, 1], got {lam}")
        return AlarmPolicy(policy=name, lam=lam, r=r)
    return AlarmPolicy(policy=name)


@dataclasses.dataclass(frozen=True)
class DaySeries:
    """People's days on a grid of their own calendar days, one row per person (module docstring).

    Attributes
    ----------
    people : pandas.Index
        ``participant_id``, one per row.
    first_day : numpy.ndarray
        ``(P,)`` int64: each person's first day, as a day number (days since 1970-01-01).
    values : dict
        Output name -> ``(P, T)`` float64, NaN where the day has no score, a dormant day included (module
        docstring). A domain policy reads every key starting ``domain.`` (:func:`domain_outputs`).
    restart : numpy.ndarray
        ``(P, T)`` bool: a burn-in window on that day, where every statistic restarts.
    valid : numpy.ndarray or None
        ``(P, T)`` bool: the person's **noon valid days**, the days holding a ``burn_in`` row (0 or 1), which a stream
        round writes on every eligible window and only on those (``models.schema.BURN_IN_OUTPUT``), so they are the
        same for every detector of one task, whatever it scores; ``None`` when the rows read carry no ``burn_in``
        (a series built by hand), so nothing here can say which days were valid.
    dormant : numpy.ndarray or None
        ``(P, T)`` bool: the days marked ``frozen`` 1, whose scores :func:`day_series` withheld; ``None`` when the
        rows read carry neither ``burn_in`` nor ``frozen`` (a series built by hand).
    """

    people: pd.Index
    first_day: np.ndarray
    values: dict[str, np.ndarray]
    restart: np.ndarray
    valid: np.ndarray | None = None
    dormant: np.ndarray | None = None

    @property
    def n_days(self) -> int:
        return int(self.restart.shape[1])

    def day_of(self, person: int, day_number: int) -> int:
        """The column of a person's calendar day (may lie outside ``0 .. n_days − 1``)."""
        return int(day_number - self.first_day[person])


def _day_numbers(dates: pd.Series | pd.DatetimeIndex) -> np.ndarray:
    """Each date's day number (days since 1970-01-01, the day it falls in). A tz-naive ``datetime64`` column is cast
    as it stands (numpy's cast floors to the day, as normalising first would), one integer a row; anything else goes
    through a ``DatetimeIndex``."""
    values = np.asarray(dates)
    if values.dtype.kind == "M":
        return values.astype("datetime64[D]").view("int64")
    return pd.DatetimeIndex(dates).normalize().values.astype("datetime64[D]").astype("int64")


def _codes(column: pd.Series) -> tuple[np.ndarray, np.ndarray]:
    """A column's integer codes and the text each stands for (``str`` of the value), with no string made a row: a
    categorical's own codes, any other column factorized once. −1 for a missing value."""
    if isinstance(column.dtype, pd.CategoricalDtype):
        return column.cat.codes.to_numpy(), np.asarray(column.cat.categories.astype(str), dtype=object)
    codes, uniques = pd.factorize(column)
    return codes, np.asarray(pd.Index(uniques).astype(str), dtype=object)


def day_series(scores: pd.DataFrame, outputs: t.Sequence[str], *, people: t.Sequence[str] | None = None,
               keep: np.ndarray | None = None) -> DaySeries:
    """People's daily outputs on their own calendar grid, from a round's ``scores`` rows (``participant_id``,
    ``date``, ``output``, ``value``), with the ``burn_in`` output as the restart days (its 1s) and the valid days (its
    rows, 0 or 1: :attr:`DaySeries.valid`), and the ``frozen`` output as the dormant days (its 1s), on which every
    score laid out is withheld (module docstring; the flags, :data:`STATE_OUTPUTS`, are laid out as stored).

    Each person's grid runs from the first to the last day any of their rows read holds. The rows are read through
    integer codes of ``participant_id`` and ``output`` (a categorical's own, as ``models.io.runs.read_round_scores``
    returns them), so memory holds a few numbers a row, never a string a row.

    Parameters
    ----------
    scores : pandas.DataFrame
        The round's ``scores`` rows (``models.io.runs.read_round_scores``), every output wanted, ``burn_in`` and
        ``frozen``; with a domain policy, its ``domain.<d>`` rows of ``feature_scores`` beside them
        (``analysis.novelty.layout.read_rows``).
    outputs : sequence of str
        The outputs to lay out.
    people : sequence of str, optional
        The people, in order; every person with a row read when ``None``. A person with no row gets an empty row.
    keep : numpy.ndarray, optional
        ``(len(scores),)`` bool: the rows read (``analysis.novelty.layout.from_rows``'s narrowing, with no copy of the
        frame); every row when ``None``.

    Raises
    ------
    ValueError
        Rows with a ``burn_in`` row on a day with no ``frozen`` row: a stream round writes both on every eligible
        window, so the rows were read without ``frozen`` and the dormant days' scores could not be withheld.
    """
    pid = schema.PARTICIPANT_ID_COLUMN
    p_codes, p_names = _codes(scores[pid])
    o_codes, o_names = _codes(scores["output"])
    read = np.ones(len(scores), dtype=bool) if keep is None else np.asarray(keep, dtype=bool)
    if people is None:
        present = np.unique(p_codes[read & (p_codes >= 0)])
        ids = pd.Index(sorted(set(p_names[present])))
    else:
        ids = pd.Index([str(p) for p in people])
    person_of = ids.get_indexer(p_names) if len(p_names) else np.zeros(0, dtype="int64")
    row = np.where(p_codes >= 0, person_of[np.maximum(p_codes, 0)] if len(person_of) else -1, -1)
    read &= row >= 0
    row = np.where(read, row, 0)
    day = _day_numbers(scores["date"])
    first = np.zeros(len(ids), dtype="int64")
    span = np.zeros(len(ids), dtype="int64")
    if read.any():
        lo = np.full(len(ids), np.iinfo("int64").max)
        hi = np.full(len(ids), np.iinfo("int64").min)
        np.minimum.at(lo, row[read], day[read])
        np.maximum.at(hi, row[read], day[read])
        seen = hi >= lo
        first[seen] = lo[seen]
        span[seen] = hi[seen] - lo[seen] + 1
    n_days = int(span.max()) if len(span) else 0
    col = day - first[row]
    value = scores["value"].to_numpy(dtype="float64")

    def rows_of(name: str) -> np.ndarray:
        return read & np.isin(o_codes, np.flatnonzero(o_names == name))

    values = {}
    for name in outputs:
        grid = np.full((len(ids), n_days), np.nan)
        here = rows_of(name)
        grid[row[here], col[here]] = value[here]
        values[name] = grid
    restart = np.zeros((len(ids), n_days), dtype=bool)
    burn = rows_of(models_schema.BURN_IN_OUTPUT)
    here = burn & (value == 1.0)
    restart[row[here], col[here]] = True
    valid = None
    if burn.any():
        valid = np.zeros((len(ids), n_days), dtype=bool)
        valid[row[burn], col[burn]] = True
    flag = rows_of(DORMANT_OUTPUT)
    dormant = None
    if burn.any() or flag.any():
        told = np.zeros((len(ids), n_days), dtype=bool)
        told[row[flag], col[flag]] = True
        if valid is not None and (valid & ~told).any():
            untold = valid & ~told
            raise ValueError(
                f"{int(untold.sum())} day(s) of {int(untold.any(axis=1).sum())} person(s) hold a "
                f"{models_schema.BURN_IN_OUTPUT} row and no {DORMANT_OUTPUT} row: a stream round writes both on every "
                f"eligible window, so these rows were read without {DORMANT_OUTPUT}, and a dormant day's score could "
                "not be withheld from the alarm policies (analysis.novelty.layout.read_rows reads it)")
        dormant = np.zeros((len(ids), n_days), dtype=bool)
        here = flag & (value == 1.0)
        dormant[row[here], col[here]] = True
        for name, grid in values.items():
            if name not in STATE_OUTPUTS:
                grid[dormant] = np.nan
    return DaySeries(people=ids, first_day=first, values=values, restart=restart, valid=valid, dormant=dormant)


def domain_outputs(series: DaySeries) -> list[str]:
    """The ``domain.<d>`` outputs a series holds, sorted: what a domain policy accumulates."""
    return sorted(k for k in series.values if k.startswith(models_schema.DOMAIN_PREFIX))


def _domains_of(series: DaySeries, policy: AlarmPolicy, m: int) -> list[str]:
    """A domain policy's domain outputs, checked (module docstring): it runs at *M* = 1, on a series holding at
    least ``r`` domains. Empty for every other policy.

    Raises
    ------
    ValueError
    """
    if not policy.per_domain:
        return []
    if int(m) != 1:
        raise ValueError(f"alarm policy {policy.label()} runs at M = 1 only (daily.m1 marks its scored days; r says "
                         f"how many domains it sums), got M = {m}")
    names = domain_outputs(series)
    check_domains(policy, len(names))
    return names


def check_domains(policy: AlarmPolicy, n_domains: int) -> None:
    """A domain policy's ``r`` against the domains it would combine (a rung's, or a series' ``domain.<d>`` outputs):
    it sums the top ``r`` per-domain statistics, so ``r`` is at most their number. Nothing for any other policy.

    Raises
    ------
    ValueError
    """
    if policy.per_domain and int(n_domains) < int(policy.r):
        raise ValueError(f"alarm policy {policy.label()} sums the top {policy.r} per-domain statistics, and there are "
                         f"{int(n_domains)} domain(s) to sum: r is at most the round's domains (a series lays them out "
                         "with analysis.novelty.layout.outputs_for)")


def _phi_inv(values: np.ndarray) -> np.ndarray:
    """``Φ⁻¹`` of domain scores, NaN kept (a day with no value): a domain score is a mid-rank quantile in (0, 1).

    Raises
    ------
    ValueError
        A value outside (0, 1), which has no finite ``Φ⁻¹``: not a domain score.
    """
    with np.errstate(invalid="ignore"):
        outside = (values <= 0.0) | (values >= 1.0)
    if outside.any():
        raise ValueError(f"{int(outside.sum())} domain score(s) outside (0, 1): a domain output is a mid-rank quantile "
                         "and Φ⁻¹ of anything else is not finite")
    return ndtri(values)


def _update(policy: AlarmPolicy, state: np.ndarray, value: np.ndarray, out: np.ndarray | None = None) -> np.ndarray:
    """One day of CUSUM's or EWMA's accumulation, combined or per domain: the one definition of each update,
    before the carry-over. ``out`` (shaped as the result, ``state`` itself allowed) receives it in place; the numbers
    are the same either way (CUSUM ``max(0, (C + z) − k)``, EWMA ``λ z + (1 − λ) E``, IEEE addition commuting)."""
    if policy.policy in ("cusum", "domain_cusum"):
        if out is None:
            return np.maximum(0.0, state + np.nan_to_num(value) - float(policy.reference))
        np.add(state, np.nan_to_num(value), out=out)
        out -= float(policy.reference)
        return np.maximum(0.0, out, out=out)
    if out is None:
        return float(policy.lam) * np.nan_to_num(value) + (1.0 - float(policy.lam)) * state
    np.multiply(state, 1.0 - float(policy.lam), out=out)
    out += float(policy.lam) * np.nan_to_num(value)
    return out


def _top_sum(statistics: t.Sequence[np.ndarray], r: int, work: t.Sequence[np.ndarray] | None = None) -> np.ndarray:
    """The sum of the ``r`` largest of the per-domain statistics, elementwise (module docstring): each inserted into a
    running top ``r`` (the larger kept, the smaller carried down, what falls off the last slot dropped), then the top
    ``r`` added largest first -- the one definition of the combination, so the free statistic and the stepping add
    the same numbers in the same order. ``work``: ``r + 2`` arrays shaped as the statistics, written into, so nothing
    is allocated (the stepping's); the result is then one of them."""
    if work is None:
        work = [np.empty_like(statistics[0]) for _ in range(int(r) + 2)]
    top, spare = list(work[:r]), list(work[r:r + 2])
    filled = 0
    for value in statistics:
        carry = value
        for i in range(filled):
            if i == r - 1:                     # the last slot: what falls off it is dropped
                np.maximum(top[i], carry, out=top[i])
                carry = None
                break
            low = spare[0] if carry is not spare[0] else spare[1]
            np.minimum(top[i], carry, out=low)
            np.maximum(top[i], carry, out=top[i])
            carry = low
        if carry is not None and filled < r:
            np.copyto(top[filled], carry)
            filled += 1
    out = top[0]
    for extra in top[1:filled]:
        out += extra
    return out


def _free_columns(series: DaySeries, policy: AlarmPolicy, m: int) -> t.Iterator[np.ndarray]:
    """The policy's statistic run with no alarm, one day column at a time (``(P,)``, NaN on a day with no score): the
    one definition :func:`free_statistic` and :func:`free_values` both read."""
    names = _domains_of(series, policy, m)
    x = series.values[policy.statistic(m)]
    if not policy.accumulates:
        for d in range(x.shape[1]):
            yield x[:, d]
        return
    if policy.per_domain:
        states = [np.zeros(x.shape[0]) for _ in names]
        for d in range(x.shape[1]):
            for j, name in enumerate(names):
                v = _phi_inv(series.values[name][:, d])
                s = np.where(series.restart[:, d], 0.0, states[j])
                states[j] = np.where(~np.isnan(v), _update(policy, s, v), s)
            yield np.where(~np.isnan(x[:, d]), _top_sum(states, int(policy.r)), np.nan)
        return
    state = np.zeros(x.shape[0])
    for d in range(x.shape[1]):
        state = np.where(series.restart[:, d], 0.0, state)
        scored = ~np.isnan(x[:, d])
        state = np.where(scored, _update(policy, state, x[:, d]), state)
        yield np.where(scored, state, np.nan)


def free_statistic(series: DaySeries, policy: AlarmPolicy, m: int) -> np.ndarray:
    """The policy's statistic on every day, run with no alarm (no restart but at a scorer reset): the values a
    threshold grid is drawn from. ``(P, T)``, NaN on a day with no score.

    The daily score itself for ``threshold`` and ``k_of_n``; CUSUM's ``C`` and EWMA's ``E`` accumulated; for a
    domain policy, the sum of the top ``r`` per-domain statistics (each carried over a day with no value for its
    domain), on its scored days. :func:`free_values` gives its values alone, without the grid.
    """
    _domains_of(series, policy, m)  # refused before anything is read
    x = series.values[policy.statistic(m)]
    out = np.full(x.shape, np.nan)
    for d, column in enumerate(_free_columns(series, policy, m)):
        out[:, d] = column
    return out


def free_values(series: DaySeries, policy: AlarmPolicy, m: int) -> np.ndarray:
    """The finite values of :func:`free_statistic`, 1-D and in no fixed order (day by day): what a quantile grid is
    drawn from, without a people x days grid held. A quantile reads the values' multiset, so it is the grid's."""
    _domains_of(series, policy, m)  # refused before anything is read
    x = series.values[policy.statistic(m)]
    out = np.empty(int(np.count_nonzero(~np.isnan(x))))  # a column is NaN wherever the statistic's output is
    filled = 0
    for column in _free_columns(series, policy, m):
        finite = column[np.isfinite(column)]
        out[filled:filled + finite.size] = finite
        filled += finite.size
    return out[:filled]


@dataclasses.dataclass(frozen=True)
class PolicyRun:
    """What :func:`run_policy` counted: per person and threshold, the false alarms on the masked days (runs,
    ``metrics.episodes.alarm_runs``) and every alarm day; per window and threshold, the column of the first alarm in it
    (−1 for none) and how many alarm days it holds."""

    counted: np.ndarray
    first: np.ndarray
    n_in: np.ndarray
    n_alarms: np.ndarray


#: The most (person, threshold) cells one pass of :func:`run_policy` holds at once, counting each domain of a domain
#: policy as a cell of its own (its state is one number per person, domain and threshold): a grid larger than this is
#: stepped through in blocks, each block the same stepping (memory, not the result).
MAX_CELLS: int = 4_000_000
#: The most people one pass lays out at a time: the stepping copies a block of people's days (the statistic, the
#: resets and, for a domain policy, each domain's ``Φ⁻¹``), never the whole series, so memory follows the block.
BLOCK_PEOPLE: int = 1024


def _active(series: DaySeries, x: np.ndarray, keep: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray]:
    """The people (those ``keep`` marks, every one when ``None``) ordered by how many columns their record spans,
    longest first, and each one's span: a day past a person's last is never stepped through."""
    present = ~np.isnan(x) | series.restart
    n_days = x.shape[1]
    last = np.where(present.any(axis=1), n_days - np.argmax(present[:, ::-1], axis=1), 0)
    rows = np.arange(x.shape[0]) if keep is None else np.flatnonzero(np.asarray(keep, dtype=bool))
    order = rows[np.argsort(-last[rows], kind="stable")]
    return order, last


def _blocks(n_thresholds: int, n_domains: int) -> tuple[int, int]:
    """``(people, thresholds)`` a pass holds: every threshold where :data:`MAX_CELLS` allows, people up to
    :data:`BLOCK_PEOPLE` within it."""
    width = max(1, n_domains)
    k_block = max(1, min(n_thresholds, MAX_CELLS // width))
    p_block = max(1, min(BLOCK_PEOPLE, MAX_CELLS // (k_block * width)))
    return p_block, k_block


def block_people(n_thresholds: int, n_domains: int) -> int:
    """The most people one pass of :func:`run_policy` steps through at once, for ``n_thresholds`` thresholds and a
    policy combining ``n_domains`` domains (0 for any other policy): :func:`_blocks`' rule, read by the memory
    estimates (``experiments.novelty.calibration_peak_bytes``)."""
    return _blocks(int(n_thresholds), int(n_domains))[0]


def _block(series: DaySeries, x: np.ndarray, names: list[str], rows: np.ndarray, last: np.ndarray):
    """One block of people's days (:func:`_steps`'s inputs), cut at the longest record among them: the statistic, the
    resets, per day how many are still inside their record, and each domain's ``Φ⁻¹`` for a domain policy."""
    spans = last[rows]
    width = int(spans.max()) if len(rows) else 0
    xs = x[rows, :width]
    rs = series.restart[rows, :width]
    zs = [_phi_inv(series.values[name][rows, :width]) for name in names]
    n_active = np.searchsorted(-spans, -np.arange(width), side="left")
    return xs, rs, n_active, zs


def _steps(x: np.ndarray, restart: np.ndarray, n_active: np.ndarray, policy: AlarmPolicy,
           thresholds: np.ndarray, *, quiet_period: int,
           domains: t.Sequence[np.ndarray] = ()) -> t.Iterator[tuple[int, int, np.ndarray]]:
    """The one stepping of every policy (module docstring): ``(day column, n, fire)`` per day, ``fire`` ``(n, K)``
    for the first ``n`` rows (the people still inside their record, rows ordered longest record first).

    The state is one number per person and threshold (CUSUM's ``C``, EWMA's ``E``; for ``k_of_n`` the last
    *n* days' flags as bits; for a domain policy one per domain, ``domains`` their ``Φ⁻¹`` grids), restarted at a
    burn-in window and after an alarm, carried over a day with no score (a day with no value for its domain); an
    alarm fires only on a scored day, and is held off for the quiet period after one.
    """
    n_people, n_days = x.shape
    thr = np.asarray(thresholds, dtype="float64")[None, :]
    state = np.zeros((n_people, thr.shape[1]))
    bits = np.zeros((n_people, thr.shape[1]), dtype="int64")
    allowed = np.zeros((n_people, thr.shape[1]), dtype="int64")  # the first column an alarm may fire again
    per_domain = [np.zeros((n_people, thr.shape[1])) for _ in domains] if policy.per_domain else []
    # A domain policy's workspace: one update's and the top r's (``_top_sum``), allocated once per pass.
    scratch = [np.empty((n_people, thr.shape[1])) for _ in range(int(policy.r) + 3)] if policy.per_domain else []
    if policy.policy == "k_of_n":
        full = (1 << int(policy.n)) - 1
        popcount = np.array([bin(i).count("1") for i in range(full + 1)], dtype="int64")
    for d in range(n_days):
        n = int(n_active[d])
        if n == 0:
            break
        reset = restart[:n, d][:, None]
        v = x[:n, d][:, None]
        scored = ~np.isnan(v)
        if policy.policy == "threshold":
            fire = scored & (v >= thr)
        elif policy.policy == "k_of_n":
            b = np.where(reset, 0, bits[:n])
            b = ((b << 1) | (scored & (v >= thr)).astype("int64")) & full
            fire = scored & (popcount[b] >= int(policy.k))
            bits[:n] = b
        elif policy.per_domain:
            # In place on the block's state (the arithmetic of _update and _top_sum, so the free statistic's numbers):
            # a reset zeroes the rows it marks, a domain with no value today is carried (a row by row copy back).
            restarted = reset[:, 0] if reset.any() else None
            for j, z in enumerate(domains):
                st = per_domain[j][:n]
                if restarted is not None:
                    st[restarted] = 0.0
                zj = z[:n, d]
                present = ~np.isnan(zj)
                if present.all():
                    _update(policy, st, zj[:, None], out=st)
                elif present.any():
                    stepped = _update(policy, st, zj[:, None], out=scratch[0][:n])
                    np.copyto(st, stepped, where=present[:, None])
            total = _top_sum([s[:n] for s in per_domain], int(policy.r), work=[w[:n] for w in scratch[1:]])
            fire = scored & (total >= thr)
        else:
            s = np.where(reset, 0.0, state[:n])
            s = np.where(scored, _update(policy, s, v), s)
            fire = scored & (s >= thr)
            state[:n] = s
        fire &= d >= allowed[:n]
        if fire.any():
            state[:n][fire] = 0.0
            bits[:n][fire] = 0
            for s in per_domain:
                s[:n][fire] = 0.0
            allowed[:n][fire] = d + int(quiet_period)
        yield d, n, fire


class _Counting:
    """The evaluation's counting over one block of people's stepping (:func:`run_policy`), apart from the stepping
    itself (:func:`_steps`, the policy's): fed each day's ``fire``, it counts

    - **false alarms as runs** (``metrics.episodes.alarm_runs``, the one definition, which this streaming count
      equals): per (person, threshold), ``in_run`` (yesterday was in alarm) and ``counted`` (the current run already
      counted), updated on every day stepped, so a day without an alarm ends a run;
    - **every alarm day** (``n_alarms``);
    - per window (a start's hot days, a pseudo-episode), the first alarm in it and the alarm days it holds.
    """

    def __init__(self, n_rows: int, n_thr: int, mask: np.ndarray | None, by_day: dict[int, list[int]],
                 windows_rows: np.ndarray, first: np.ndarray, n_in: np.ndarray):
        self.counted = np.zeros((n_rows, n_thr), dtype="int64")
        self.n_alarms = np.zeros((n_rows, n_thr), dtype="int64")
        self.mask = mask
        self.by_day = by_day
        self.windows_rows = windows_rows
        self.first = first
        self.n_in = n_in

    def run(self, steps: t.Iterator[tuple[int, int, np.ndarray]], ks: slice) -> None:
        """Count one pass of :func:`_steps` over the thresholds ``ks``."""
        width = ks.stop - ks.start
        in_run = np.zeros((self.counted.shape[0], width), dtype=bool)
        run_counted = np.zeros_like(in_run)
        running = False                                 # some run is open: a quiet day must close it
        for d, n, fire in steps:
            if not fire.any():
                if running:
                    in_run[:n] = False
                    running = False
                continue
            self.n_alarms[:n, ks] += fire
            if self.mask is not None:
                new = fire & ~in_run[:n]
                run_counted[:n][new] = False
                now = fire & self.mask[:n, d][:, None] & ~run_counted[:n]
                self.counted[:n, ks] += now
                run_counted[:n] |= now
                in_run[:n] = fire
                running = True
            for w in self.by_day.get(d, ()):
                row = self.windows_rows[w]
                if row >= n:
                    continue
                hit = fire[row]
                self.n_in[w, ks] += hit
                self.first[w, ks] = np.where(hit & (self.first[w, ks] < 0), d, self.first[w, ks])


def _window_days(window: t.Sequence[t.Any]) -> np.ndarray:
    """A window's columns: ``(row, first, last)`` (both in, a contiguous stretch) or ``(row, columns)`` (any set of
    columns, such as a start's hot days)."""
    if len(window) == 3:
        return np.arange(int(window[1]), int(window[2]) + 1, dtype="int64")
    return np.unique(np.asarray(window[1], dtype="int64"))


def run_policy(
    series: DaySeries,
    policy: AlarmPolicy,
    m: int,
    thresholds: np.ndarray,
    *,
    quiet_period: int,
    count_mask: np.ndarray | None = None,
    windows: t.Sequence[tuple] = (),
    people: np.ndarray | None = None,
    totals: bool = False,
) -> PolicyRun:
    """Run one policy at every threshold of a grid at once (module docstring), and count what the evaluation reads.

    The stepping (:func:`_steps`) is the policy's; the counting (:class:`_Counting`) is the evaluation's, the same for
    every policy: the **false alarms** on the days ``count_mask`` marks, each a run of consecutive alarm days holding at
    least one such day (``metrics.episodes.alarm_runs``, which this count equals), and per window its first alarm.

    Parameters
    ----------
    series : DaySeries
    policy : AlarmPolicy
    m : int
        The *M* of the daily score the policy reads (1 for a domain policy).
    thresholds : numpy.ndarray
        ``(K,)``: the thresholds (``threshold``, ``k_of_n``) or levels ``h`` (the accumulators).
    quiet_period : int
        *R*, in days.
    count_mask : numpy.ndarray, optional
        ``(P, T)`` bool: the days whose false alarms are counted (``PolicyRun.counted``); none when ``None``.
    windows : sequence of tuple
        The windows whose first alarm is wanted (``PolicyRun.first``): ``(person row, first column, last column)``,
        both columns in, or ``(person row, columns)``, any set of columns (a start's hot days, a pseudo-episode).
        A column off the person's record holds no alarm.
    people : numpy.ndarray, optional
        ``(P,)`` bool: the people run (the calibration's controls with a cold day); every one when ``None``. A
        person not run has no alarm, and a window of theirs none.
    totals : bool
        ``counted`` and ``n_alarms`` summed over the people, ``(1, K)``: what a calibration reads, without a
        people x thresholds count held (the same sums).

    Returns
    -------
    PolicyRun
        ``counted`` ``(P, K)`` int, the false alarms (``(1, K)`` with ``totals``); ``first`` ``(W, K)`` int (−1: no
        alarm in it); ``n_in`` ``(W, K)`` int, the alarm days in it; ``n_alarms`` ``(P, K)`` int, every alarm day
        (``(1, K)`` with ``totals``).

    Raises
    ------
    ValueError
        A domain policy at *M* other than 1, or on a series holding fewer than its ``r`` domains, or a domain score
        outside (0, 1).
    """
    thresholds = np.atleast_1d(np.asarray(thresholds, dtype="float64"))
    names = _domains_of(series, policy, m)
    x = series.values[policy.statistic(m)]
    n_people = x.shape[0]
    n_thr = len(thresholds)
    order, last = _active(series, x, people)
    rank = np.full(n_people, -1, dtype="int64")
    rank[order] = np.arange(len(order))
    mask = None if count_mask is None else np.asarray(count_mask, dtype=bool)
    counted = np.zeros((1 if totals else n_people, n_thr), dtype="int64")
    n_alarms = np.zeros((1 if totals else n_people, n_thr), dtype="int64")
    windows = list(windows)
    first = np.full((len(windows), n_thr), -1, dtype="int64")
    n_in = np.zeros((len(windows), n_thr), dtype="int64")
    p_block, k_block = _blocks(n_thr, len(names))
    by_block: dict[int, dict[int, list[int]]] = {}
    window_rows = np.full(len(windows), -1, dtype="int64")
    for w, window in enumerate(windows):
        row = int(window[0])
        if rank[row] < 0:
            continue
        block = int(rank[row]) // p_block
        window_rows[w] = int(rank[row]) - block * p_block
        days = by_block.setdefault(block, {})
        cols = _window_days(window)
        for d in cols[(cols >= 0) & (cols < int(last[row]))].tolist():
            days.setdefault(d, []).append(w)
    for a in range(0, len(order), p_block):
        rows = order[a:a + p_block]
        if last[rows[0]] == 0:
            break                                       # the rest have no record
        xs, rs, n_active, zs = _block(series, x, names, rows, last)
        counting = _Counting(len(rows), n_thr, None if mask is None else mask[rows, :xs.shape[1]],
                             by_block.get(a // p_block, {}), window_rows, first, n_in)
        for lo_k in range(0, n_thr, k_block):
            ks = slice(lo_k, min(lo_k + k_block, n_thr))
            counting.run(_steps(xs, rs, n_active, policy, thresholds[ks], quiet_period=quiet_period, domains=zs), ks)
        if totals:
            counted[0] += counting.counted.sum(axis=0)
            n_alarms[0] += counting.n_alarms.sum(axis=0)
        else:
            counted[rows] = counting.counted
            n_alarms[rows] = counting.n_alarms
    return PolicyRun(counted=counted, first=first, n_in=n_in, n_alarms=n_alarms)


def alarm_days(series: DaySeries, policy: AlarmPolicy, m: int, threshold: float, *, quiet_period: int,
               people: np.ndarray | None = None) -> np.ndarray:
    """``(P, T)`` bool: the days an alarm fires at one threshold (the stepping :func:`run_policy` runs), on the people
    ``people`` marks (``(P,)`` bool; everyone when ``None``), a person not run having none.

    Raises
    ------
    ValueError
        As :func:`run_policy`.
    """
    names = _domains_of(series, policy, m)
    x = series.values[policy.statistic(m)]
    order, last = _active(series, x, people)
    p_block, _ = _blocks(1, len(names))
    out = np.zeros(series.restart.shape, dtype=bool)
    for a in range(0, len(order), p_block):
        rows = order[a:a + p_block]
        if last[rows[0]] == 0:
            break
        xs, rs, n_active, zs = _block(series, x, names, rows, last)
        for d, n, fire in _steps(xs, rs, n_active, policy, np.array([float(threshold)]), quiet_period=quiet_period,
                                 domains=zs):
            out[rows[:n], d] = fire[:, 0]
    return out
