"""Feature effects for the table models: which way an input moves the prediction, and how much units differ.

Two readings of one input, both in the units the predictions report (a
class's probability, or the value in the target's units), both on one **grid**
of the input's values (:func:`grid`) shared by every curve of the input, so
the rounds of a pooled explanation are read at the same points.

ALE, first order (Apley & Zhu 2020)
    The grid's edges ``z_0 < ... < z_B`` cut the input's range into bins. A unit
    in bin *b* (``z_{b-1} < x_j <= z_b``, the first bin closed on the left, as
    Apley's R package ``ALEPlot`` cuts) has the **local effect**
    ``f(x with x_j := z_b) - f(x with x_j := z_{b-1})``: the model's change
    across the bin, everything else about the unit passed as it is, missing
    values included, as the model reads them. A bin's **increment** is the mean
    local effect of its units; the curve is the running sum of the increments
    from 0 at ``z_0``, centred as ``ALEPlot`` centres it (:func:`centre`). The
    **spread** of a bin is the standard deviation of its units' local effects:
    how much units differ in the effect of crossing it. Units missing the
    input are left out of its curves and counted.

    The implementation is our own because the reference packages do not fit
    wearable features: ``effector``'s ALE takes equal-width bins only (a skewed
    feature leaves most bins nearly empty), centres on a uniform grid of the
    range, and refuses missing values. The tests hold ours to ``effector``'s
    on ``effector``'s own edges.

c-ICE, centred individual conditional expectation (Goldstein et al. 2015)
    For a few units, one line each: the model's prediction with the input set
    to each grid value, minus the line's value at ``z_0``. Computed with
    scikit-learn's ``partial_dependence`` (``kind="individual"``,
    ``method="brute"``, the grid as ``custom_values``). A line reads the model
    on combinations of values no one may have; ALE reads it only within a bin
    around each unit's own value.

One round at a time
-------------------
Under cross-fitting each round's model is read on the part it held out, one
round in memory at a time. :func:`grid` needs only every round's values of the
input, collected first. :func:`round_sums` then reduces one round's local
effects to per-bin sums (count, sum, sum of squares; :class:`BinSums`), which
add exactly across rounds (:func:`merge`). :func:`ale_rows` draws every curve
from the sums alone:

- a **round's curve** from its own sums: that round's model on that round's
  part. A round leaving some bin empty has no curve for the input, and is
  listed;
- the **pooled curve** from the merged sums: each bin's increment is the
  unit-weighted mean of the rounds' increments, the ALE of the cross-fitted
  predictor (each unit read by the model that held it out). Its spread is the
  standard deviation over every round's local effects in the bin.

Which inputs
------------
:func:`default_inputs` picks up to :data:`DEFAULT_EFFECT_INPUTS` single inputs,
in order of their group's pooled grouped permutation loss, then their own, at
most :data:`DEFAULT_EFFECT_PER_GROUP` per group. Choosing which curves to draw
from a held-out importance fits nothing: it is a display choice.
"""

from __future__ import annotations

import dataclasses
import functools
import typing as t

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from riseup.models import explain
from riseup.models.explain import tables

__all__ = [
    "DEFAULT_ALE_BINS",
    "DEFAULT_EFFECT_INPUTS",
    "DEFAULT_EFFECT_PER_GROUP",
    "DEFAULT_ICE_PEOPLE",
    "DEFAULT_MIN_BIN_UNITS",
    "AleRows",
    "BinSums",
    "Curve",
    "ale_predictions",
    "ale_rows",
    "bin_index",
    "bin_sums",
    "centre",
    "concat_rows",
    "curve",
    "default_inputs",
    "grid",
    "ice_lines",
    "ice_rows",
    "ice_sample",
    "merge",
    "n_bins_for",
    "round_sums",
]

#: The most bins an input's ALE grid has.
DEFAULT_ALE_BINS: int = 20
#: The fewest observed units per bin the smallest round is cut for: its observed units divided by this, rounded
#: down, caps the bins, so a small round has wide bins rather than empty ones.
DEFAULT_MIN_BIN_UNITS: int = 10
#: The most people per round whose c-ICE lines are drawn, one unit each.
DEFAULT_ICE_PEOPLE: int = 50
#: The most inputs whose effects are read when none are named.
DEFAULT_EFFECT_INPUTS: int = 10
#: The most of those inputs taken from one input group.
DEFAULT_EFFECT_PER_GROUP: int = 2

Predict = t.Callable[[pd.DataFrame], np.ndarray]

_KEY = ["participant_id", "window_start", "window_end"]


# --- the grid ----------------------------------------------------------------------------------------


def _observed(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype="float64").reshape(-1)
    return values[~np.isnan(values)]


def n_bins_for(observed_per_round: t.Sequence[int], *, n_bins: int = DEFAULT_ALE_BINS,
               min_bin_units: int = DEFAULT_MIN_BIN_UNITS) -> int:
    """*B*, the quantile grid's bins: ``n_bins``, cut to the smallest round's observed units over ``min_bin_units``.

    Rounds observing none of the input are left out of the rule (they have no
    curve to keep whole). At least one bin while any unit is observed, so a
    round smaller than ``min_bin_units`` still gives the input one bin over its
    range; 0 where no unit is observed.

    Parameters
    ----------
    observed_per_round : sequence of int
        Each round's units observing the input (a single piece: one count).
    n_bins, min_bin_units : int
        At least 1.
    """
    if int(n_bins) < 1 or int(min_bin_units) < 1:
        raise ValueError(f"n_bins and min_bin_units are at least 1, got {n_bins} and {min_bin_units}")
    counts = [int(c) for c in observed_per_round if int(c) > 0]
    if not counts:
        return 0
    return max(1, min(int(n_bins), min(counts) // int(min_bin_units)))


def grid(values_per_round: t.Sequence[np.ndarray] | np.ndarray, *, n_bins: int = DEFAULT_ALE_BINS,
         min_bin_units: int = DEFAULT_MIN_BIN_UNITS) -> np.ndarray:
    """An input's grid, shared by every curve of it: the edges ``z_0 < ... < z_B``.

    - Where the input has at most ``n_bins + 1`` distinct observed values, the
      edges are those values, so a count or a level is never skipped.
    - Otherwise the edges are the quantiles ``0, 1/B, ..., 1`` of its observed
      values over every unit explained, duplicates dropped, with *B* from
      :func:`n_bins_for`. The quantile is the empirical distribution's inverse
      (``ALEPlot``'s type 1; numpy's ``inverted_cdf``), so every edge is an
      observed value and every bin holds at least one unit.

    Parameters
    ----------
    values_per_round : sequence of numpy.ndarray, or one array
        Each round's values of the input, NaN where missing (left out); one
        array (or ``pandas.Series``) for a single piece.
    n_bins, min_bin_units : int
        As :func:`n_bins_for`.

    Returns
    -------
    numpy.ndarray
        float64, strictly increasing; fewer than 2 edges (no bin) where the
        input is constant or never observed.
    """
    one = isinstance(values_per_round, (np.ndarray, pd.Series))
    rounds = [values_per_round] if one else list(values_per_round)
    observed = [_observed(v) for v in rounds]
    pooled = np.concatenate(observed) if observed else np.zeros(0)
    distinct = np.unique(pooled)
    if len(distinct) <= int(n_bins) + 1:
        return distinct.astype("float64")
    b = n_bins_for([len(v) for v in observed], n_bins=n_bins, min_bin_units=min_bin_units)
    edges = np.quantile(pooled, np.arange(b + 1) / b, method="inverted_cdf")
    return np.unique(edges).astype("float64")


def bin_index(x: np.ndarray, edges: np.ndarray) -> np.ndarray:
    """Each value's bin, from 0: ``z_{b-1} < x <= z_b`` is bin ``b - 1``, ``z_0`` itself in bin 0.

    Raises
    ------
    ValueError
        A value outside ``[z_0, z_B]``, or NaN: the grid is drawn from every unit explained, so either means the
        grid is not this input's.
    """
    x = np.asarray(x, dtype="float64")
    edges = np.asarray(edges, dtype="float64")
    outside = np.isnan(x) | (x < edges[0]) | (x > edges[-1])
    if outside.any():
        raise ValueError(f"{int(outside.sum())} value(s) lie outside the grid [{edges[0]}, {edges[-1]}]: the grid "
                         "is drawn from every unit explained")
    return np.maximum(np.searchsorted(edges, x, side="left"), 1) - 1


# --- one round's local effects, reduced --------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class BinSums:
    """One round's local effects of one input, reduced to per-bin sums that add exactly across rounds.

    Attributes
    ----------
    edges : numpy.ndarray
        ``(B + 1,)``: the input's grid.
    outputs : list of str
        The outputs, in the order of ``total``'s and ``squares``' last axis.
    count : numpy.ndarray
        ``(B,)`` int64: the units in each bin.
    total, squares : numpy.ndarray
        ``(B, n_outputs)``: the sum of the bin's local effects, and of their squares.
    n_missing : int
        The units missing the input, left out.
    """

    edges: np.ndarray
    outputs: list[str]
    count: np.ndarray
    total: np.ndarray
    squares: np.ndarray
    n_missing: int


def _predicted(predict: Predict, frame: pd.DataFrame, n_outputs: int) -> np.ndarray:
    out = np.asarray(predict(frame), dtype="float64")
    if out.shape != (len(frame), n_outputs):
        raise ValueError(f"predict gave shape {out.shape} for {len(frame)} unit(s); expected {(len(frame), n_outputs)}"
                         ", one column per output explained")
    if not np.isfinite(out).all():
        raise ValueError(f"the model predicted {int((~np.isfinite(out)).sum())} value(s) that are not finite")
    return out


def _set(frame: pd.DataFrame, column: str, values: np.ndarray) -> pd.DataFrame:
    out = frame.copy()
    out[column] = np.asarray(values, dtype="float64")
    return out


def bin_sums(predict: Predict, X: pd.DataFrame, column: str, edges: np.ndarray, *,
             outputs: t.Sequence[str]) -> BinSums:
    """One round's local effects of one input (module docstring), reduced to :class:`BinSums`.

    Parameters
    ----------
    predict : callable
        A frame of ``X``'s columns -> ``(n_rows, len(outputs))``: the round's
        model's predictions in the units they report. It is handed a subset of
        ``X``'s rows with their index, so it may look up each row's unit by it.
    X : pandas.DataFrame
        The round's units' inputs, one row per unit, the model's columns.
    column : str
        The input.
    edges : numpy.ndarray
        Its grid (:func:`grid`), drawn from every round's units.
    outputs : sequence of str

    Raises
    ------
    ValueError
        Predictions of another shape, or not finite; a value outside the grid.
    """
    edges = np.asarray(edges, dtype="float64")
    outputs = list(outputs)
    n_bins = max(len(edges) - 1, 0)
    values = X[column].to_numpy(dtype="float64")
    seen = ~np.isnan(values)
    count = np.zeros(n_bins, dtype="int64")
    total = np.zeros((n_bins, len(outputs)))
    squares = np.zeros((n_bins, len(outputs)))
    if n_bins and seen.any():
        units = X.loc[seen]
        bins = bin_index(values[seen], edges)
        effect = (_predicted(predict, _set(units, column, edges[bins + 1]), len(outputs))
                  - _predicted(predict, _set(units, column, edges[bins]), len(outputs)))
        count = np.bincount(bins, minlength=n_bins).astype("int64")
        for o in range(len(outputs)):
            total[:, o] = np.bincount(bins, weights=effect[:, o], minlength=n_bins)
            squares[:, o] = np.bincount(bins, weights=effect[:, o] ** 2, minlength=n_bins)
    return BinSums(edges=edges, outputs=outputs, count=count, total=total, squares=squares,
                   n_missing=int((~seen).sum()))


def round_sums(predict: Predict, X: pd.DataFrame, grids: t.Mapping[str, np.ndarray], *, outputs: t.Sequence[str],
               progress: bool = False) -> dict[str, BinSums]:
    """:func:`bin_sums` of every input of ``grids`` on one round's units: what the round leaves for the curves.

    ``progress``: a ``tqdm`` bar over the inputs.
    """
    return {column: bin_sums(predict, X, column, edges, outputs=outputs)
            for column, edges in tqdm(grids.items(), desc="ALE inputs", unit="input", disable=not progress)}


def merge(sums: t.Iterable[BinSums]) -> BinSums:
    """Several rounds' :class:`BinSums` of one input as one: the counts and sums added.

    Raises
    ------
    ValueError
        No sums, or sums on different grids or outputs.
    """
    sums = list(sums)
    if not sums:
        raise ValueError("no round's sums to merge")
    first = sums[0]
    for other in sums[1:]:
        if not np.array_equal(other.edges, first.edges) or other.outputs != first.outputs:
            raise ValueError("the rounds' sums are on different grids or outputs: every curve of an input shares "
                             "its grid")
    return BinSums(edges=first.edges, outputs=list(first.outputs), count=sum(s.count for s in sums),
                   total=sum(s.total for s in sums), squares=sum(s.squares for s in sums),
                   n_missing=sum(s.n_missing for s in sums))


# --- the curves --------------------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Curve:
    """One ALE curve of one input, on its grid.

    Attributes
    ----------
    edges : numpy.ndarray
        ``(B + 1,)``.
    value : numpy.ndarray
        ``(B + 1, n_outputs)``: the centred curve at each edge.
    uncentred : numpy.ndarray
        ``(B + 1, n_outputs)``: the running sum of the increments, 0 at ``z_0``.
    spread : numpy.ndarray
        ``(B + 1, n_outputs)``: the standard deviation of the local effects in the bin ending at each edge; NaN
        at ``z_0``.
    count : numpy.ndarray
        ``(B,)``: the units in each bin.
    """

    edges: np.ndarray
    value: np.ndarray
    uncentred: np.ndarray
    spread: np.ndarray
    count: np.ndarray


def centre(uncentred: np.ndarray, count: np.ndarray) -> np.ndarray:
    """``ALEPlot``'s centring: the curve minus its count-weighted trapezoid mean.

    ``g - sum_b n_b (g(z_{b-1}) + g(z_b)) / 2 / sum_b n_b``, so the curve's mean
    over the units is about zero where their values spread across each bin. For a
    binary or few-valued input, whose units sit on the edges, it is not: a flag held
    by a tenth of the units with an effect of 2 gives ``[-1, 1]``, and the units'
    mean -0.8.

    Parameters
    ----------
    uncentred : numpy.ndarray
        ``(B + 1,)`` or ``(B + 1, n_outputs)``.
    count : numpy.ndarray
        ``(B,)``, not all zero.
    """
    g = np.asarray(uncentred, dtype="float64")
    n = np.asarray(count, dtype="float64")
    middle = (g[:-1] + g[1:]) / 2.0
    weights = n.reshape((-1,) + (1,) * (g.ndim - 1))
    return g - (weights * middle).sum(axis=0) / n.sum()


def curve(sums: BinSums) -> Curve | None:
    """The ALE curve the sums give, or ``None`` where the grid has no bin or a bin holds no unit."""
    count = np.asarray(sums.count)
    if len(count) == 0 or (count == 0).any():
        return None
    mean = sums.total / count[:, None]
    variance = np.clip(sums.squares / count[:, None] - mean**2, 0.0, None)
    uncentred = np.vstack([np.zeros((1, mean.shape[1])), np.cumsum(mean, axis=0)])
    spread = np.vstack([np.full((1, mean.shape[1]), np.nan), np.sqrt(variance)])
    return Curve(edges=np.asarray(sums.edges, dtype="float64"), value=centre(uncentred, count),
                 uncentred=uncentred, spread=spread, count=count.astype("int64"))


def _curve_rows(found: Curve, *, column: str, outputs: list[str], label: str, scale: str) -> list[pd.DataFrame]:
    """A curve's rows but their unit's columns, all null on an ALE row (:func:`_without_unit`)."""
    n = len(found.edges)
    frames = []
    for o, output in enumerate(outputs):
        frames.append(pd.DataFrame({
            "method": "ale", "round": label, "input": column, "output": output,
            "position": pd.array(np.arange(n), dtype="Int64"),
            "x": found.edges, "value": found.value[:, o], "spread": found.spread[:, o], "scale": scale,
            "n_units": pd.array([pd.NA] + [int(c) for c in found.count], dtype="Int64"),
        }))
    return frames


@dataclasses.dataclass(frozen=True)
class AleRows:
    """What :func:`ale_rows` gives: the rows of ``effects.parquet``, and what the manifest records per input.

    Attributes
    ----------
    rows : pandas.DataFrame
        On ``tables.EFFECT_COLUMNS``: method ``ale``.
    inputs : dict
        Input -> ``{"n_units_missing": int, "rounds_without_curve": [part, ...]}``.
    """

    rows: pd.DataFrame
    inputs: dict[str, dict[str, t.Any]]


def ale_rows(sums: t.Mapping[str, t.Mapping[int | None, BinSums]], *, scale: str) -> AleRows:
    """``effects.parquet``'s ALE rows of every input, from each round's sums alone.

    Parameters
    ----------
    sums : mapping
        Input -> piece's outer part -> its :class:`BinSums` (:func:`round_sums`).
        A single piece is keyed ``None`` and writes the ``"all"`` curve only; a
        pooled explanation (integer parts) writes the pooled ``"all"`` curve and
        each round's.
    scale : str
        ``probability`` or ``target_units`` (``tables.EFFECT_SCALES``).

    Returns
    -------
    AleRows
        A round leaving some bin of the input empty writes no curve for it and is listed in
        ``rounds_without_curve``; an input with no pooled curve (constant, or never observed) writes no row, and
        every round of it is listed.
    """
    frames: list[pd.DataFrame] = []
    record: dict[str, dict[str, t.Any]] = {}
    for column, by_part in sums.items():
        parts = list(by_part)
        pooled = curve(merge(by_part.values()))
        missing = sum(s.n_missing for s in by_part.values())
        without: list[int] = []
        if pooled is not None:
            outputs = list(next(iter(by_part.values())).outputs)
            frames += _curve_rows(pooled, column=column, outputs=outputs, label=tables.ROUND_ALL, scale=scale)
        for part in parts:
            if part is None:
                continue
            own = curve(by_part[part]) if pooled is not None else None
            if own is None:
                without.append(int(part))
                continue
            frames += _curve_rows(own, column=column, outputs=list(by_part[part].outputs),
                                  label=tables.round_label(part), scale=scale)
        record[str(column)] = {"n_units_missing": int(missing), "rounds_without_curve": sorted(without)}
    if not frames:
        return AleRows(rows=tables.empty_effects(), inputs=record)
    return AleRows(rows=_without_unit(pd.concat(frames, ignore_index=True)), inputs=record)


def _without_unit(rows: pd.DataFrame) -> pd.DataFrame:
    """ALE rows on the contract, their unit's columns null, added once the curves are joined (pandas warns when it
    joins frames whose time columns hold nothing)."""
    n = len(rows)
    rows = rows.assign(participant_id=pd.array([pd.NA] * n, dtype="string"),
                       window_start=pd.Series(pd.NaT, index=rows.index, dtype="datetime64[ns]"),
                       window_end=pd.Series(pd.NaT, index=rows.index, dtype="datetime64[ns]"))
    return rows.astype(tables.EFFECT_DTYPES)[tables.EFFECT_COLUMNS]


def concat_rows(frames: t.Iterable[pd.DataFrame]) -> pd.DataFrame:
    """Effect rows of several frames (``tables.EFFECT_COLUMNS``) as one: ALE's, whose unit columns are null, and
    c-ICE's. The time columns are joined as arrays, since pandas warns when it joins a time column holding
    nothing."""
    frames = [f for f in frames if len(f)]
    if not frames:
        return tables.empty_effects()
    times = ["window_start", "window_end"]
    out = pd.concat([f.drop(columns=times) for f in frames], ignore_index=True)
    for column in times:
        out[column] = np.concatenate([f[column].to_numpy(dtype="datetime64[ns]") for f in frames])
    return out.astype(tables.EFFECT_DTYPES)[tables.EFFECT_COLUMNS]


# --- c-ICE -------------------------------------------------------------------------------------------


@functools.cache
def _estimator_class() -> type:
    """The class of :data:`_Estimator`, built on first use so scikit-learn is imported only when ICE is read."""
    from sklearn.base import BaseEstimator, RegressorMixin

    class _Estimator(RegressorMixin, BaseEstimator):
        """What scikit-learn's ``partial_dependence`` is handed: a fitted model it may only predict with.

        A regressor whatever the task, so ``partial_dependence`` reads
        ``predict`` (the outputs as the predictions report them, one column
        each) and never a ``predict_proba`` it would cut to one class.
        """

        def __init__(self, predict_fn: Predict | None = None) -> None:
            self.predict_fn = predict_fn
            self.fitted_ = True  # what scikit-learn's check_is_fitted looks for

        def fit(self, *args, **kwargs):  # pragma: no cover -- scikit-learn never calls it here
            raise TypeError("a kept model is explained, never fitted")

        def predict(self, X):
            return self.predict_fn(X)

    return _Estimator


def __getattr__(name: str) -> t.Any:
    """``effects._Estimator``, the shim class, built lazily (:func:`_estimator_class`)."""
    if name == "_Estimator":
        return _estimator_class()
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def ice_sample(keys: pd.DataFrame, *, n_people: int = DEFAULT_ICE_PEOPLE, seed: t.Any) -> np.ndarray:
    """The units whose c-ICE lines are drawn: a seeded sample of at most ``n_people`` people, one unit each.

    Parameters
    ----------
    keys : pandas.DataFrame
        The units' key, one row per unit (``participant_id`` read).
    n_people : int
    seed
        ``numpy.random.default_rng``'s seed: the explanation's ``ale`` seed with
        the round's part, so each round draws its own.

    Returns
    -------
    numpy.ndarray
        Row positions of ``keys``, increasing.
    """
    rng = np.random.default_rng(seed)
    pids = keys["participant_id"].astype(str).to_numpy()
    people = np.unique(pids)
    if len(people) > int(n_people):
        people = np.sort(rng.choice(people, size=int(n_people), replace=False))
    rows = [int(rng.choice(np.flatnonzero(pids == person))) for person in people]
    return np.sort(np.asarray(rows, dtype="int64"))


def ice_lines(predict: Predict, X: pd.DataFrame, column: str, edges: np.ndarray, *,
              n_outputs: int) -> np.ndarray:
    """Each unit's predictions with the input set to each grid value: scikit-learn's ``partial_dependence``.

    Parameters
    ----------
    predict : callable
        As :func:`bin_sums`; handed ``X``'s rows with their index.
    X : pandas.DataFrame
        The units, every one observing the input.
    column : str
    edges : numpy.ndarray
        The input's grid.
    n_outputs : int

    Returns
    -------
    numpy.ndarray
        ``(n_units, n_points, n_outputs)``, uncentred.
    """
    from sklearn.inspection import partial_dependence

    edges = np.asarray(edges, dtype="float64")
    if len(X) == 0:
        return np.zeros((0, len(edges), int(n_outputs)))
    frame = _set(X, column, X[column].to_numpy(dtype="float64"))  # partial_dependence refuses an integer column

    def checked(rows: pd.DataFrame) -> np.ndarray:
        return _predicted(predict, rows, int(n_outputs))

    found = partial_dependence(_estimator_class()(checked), frame, [column], kind="individual", method="brute",
                               custom_values={column: edges})
    lines = np.asarray(found["individual"], dtype="float64")  # (n_outputs, n_units, n_points)
    return np.moveaxis(lines.reshape(int(n_outputs), len(X), len(edges)), 0, -1)


def ice_rows(predict: Predict, X: pd.DataFrame, keys: pd.DataFrame, grids: t.Mapping[str, np.ndarray], *,
             outputs: t.Sequence[str], part: int | None, scale: str, progress: bool = False) -> pd.DataFrame:
    """``effects.parquet``'s c-ICE rows of one round: a line per sampled unit and input, centred at ``z_0``.

    Parameters
    ----------
    predict : callable
        The round's model (:func:`bin_sums`).
    X : pandas.DataFrame
        The sampled units' inputs (:func:`ice_sample`), one row per unit.
    keys : pandas.DataFrame
        Their key (``participant_id``, ``window_start``, ``window_end``), row for row.
    grids : mapping
        Input -> its grid.
    outputs : sequence of str
    part : int or None
        The round's outer part (``round``), ``None`` for a single piece (``"all"``).
    scale : str
        As :func:`ale_rows`.
    progress : bool
        A ``tqdm`` bar over the inputs.

    Returns
    -------
    pandas.DataFrame
        On ``tables.EFFECT_COLUMNS``: method ``ice``; a unit missing an input draws no line for it.
    """
    outputs = list(outputs)
    keys = keys[_KEY].reset_index(drop=True)
    label = tables.round_label(part)
    frames = []
    for column, edges in tqdm(grids.items(), desc="ICE inputs", unit="input", disable=not progress):
        edges = np.asarray(edges, dtype="float64")
        seen = X[column].notna().to_numpy(dtype=bool)
        if len(edges) < 2 or not seen.any():
            continue
        lines = ice_lines(predict, X.loc[seen], column, edges, n_outputs=len(outputs))
        centred = lines - lines[:, :1, :]
        mine = keys.loc[seen].reset_index(drop=True)
        n_units, n_points = centred.shape[:2]
        for o, output in enumerate(outputs):
            frames.append(pd.DataFrame({
                "method": "ice", "round": label, "input": column, "output": output,
                "participant_id": np.repeat(mine["participant_id"].astype(str).to_numpy(), n_points),
                "window_start": np.repeat(mine["window_start"].to_numpy(), n_points),
                "window_end": np.repeat(mine["window_end"].to_numpy(), n_points),
                "position": pd.array(np.tile(np.arange(n_points), n_units), dtype="Int64"),
                "x": np.tile(edges, n_units), "value": centred[:, :, o].reshape(-1), "spread": np.nan,
                "scale": scale, "n_units": pd.array([pd.NA] * (n_units * n_points), dtype="Int64"),
            }))
    if not frames:
        return tables.empty_effects()
    return pd.concat(frames, ignore_index=True).astype(tables.EFFECT_DTYPES)[tables.EFFECT_COLUMNS]


# --- which inputs, and the cost ----------------------------------------------------------------------


def default_inputs(importance: pd.DataFrame, groups: t.Mapping[str, t.Sequence[str]], *,
                   n: int = DEFAULT_EFFECT_INPUTS, per_group: int = DEFAULT_EFFECT_PER_GROUP) -> list[str]:
    """The inputs whose effects are read when none are named: by the pooled permutation losses.

    Single inputs, in order of their group's pooled grouped loss, then their
    own pooled loss (ties by name), at most ``per_group`` from one group and
    ``n`` in all. An input in no group stands as a group of its own, its own
    loss its group's. A loss that is not finite ranks last.

    Parameters
    ----------
    importance : pandas.DataFrame
        An explanation's importance rows (``tables.IMPORTANCE_COLUMNS``); its
        pooled (``round`` ``"all"``) permutation rows are read.
    groups : mapping
        Group name -> its columns (``models.explain.explanations.input_groups``).
    n, per_group : int

    Raises
    ------
    explain.ExplainRefused
        No pooled permutation loss of a single input: the default needs permutation importance in the same
        explanation.
    """
    rows = importance.loc[(importance["method"] == "permutation") & (importance["statistic"] == "loss_of_score")
                          & (importance["round"] == tables.ROUND_ALL)]
    own = {str(r.input): float(r.value) for r in rows.loc[rows["kind"] == "input"].itertuples()}
    if not own:
        raise explain.ExplainRefused("the default effect inputs are chosen by their pooled permutation loss: run "
                                     "permutation importance in the same explanation, or name the inputs")
    grouped = {str(r.input): float(r.value) for r in rows.loc[rows["kind"] == "group"].itertuples()}
    group_of: dict[str, str] = {}
    for name, members in groups.items():
        for member in members:
            group_of.setdefault(str(member), str(name))

    def rank(value: float) -> float:
        return -value if np.isfinite(value) else np.inf

    def key(column: str) -> tuple[float, float, str, str]:
        group = group_of.get(column)
        group_loss = grouped.get(group, np.nan) if group is not None else own[column]
        return rank(group_loss), rank(own[column]), group or column, column

    chosen: list[str] = []
    taken: dict[str, int] = {}
    for column in sorted(own, key=key):
        group = group_of.get(column, column)
        if taken.get(group, 0) >= int(per_group):
            continue
        chosen.append(column)
        taken[group] = taken.get(group, 0) + 1
        if len(chosen) >= int(n):
            break
    return chosen


def ale_predictions(n_units: int, *, n_inputs: int, n_ice_units: int, n_bins: int = DEFAULT_ALE_BINS) -> int:
    """At most how many unit predictions the effects make: two per unit and input for ALE, and one per grid point
    of each c-ICE line (a grid has at most ``n_bins + 1`` points; units missing an input are not predicted)."""
    return int(n_inputs) * (2 * int(n_units) + (int(n_bins) + 1) * int(n_ice_units))
