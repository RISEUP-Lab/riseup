"""Permutation importance: the score a model loses when one input, or one group of inputs, is shuffled across units.

The one method that applies to **every**
kept model -- a table model, a network on the arrays, a floor -- because it asks
the model nothing but its predictions: shuffle an input's values across the
units explained (breaking its link with everything else about a unit), predict
again, and score the predictions; the score lost is how much the model relies on
the input. Repeated ``n_repeats`` times with fresh shuffles and averaged.

Three forms, one algorithm
--------------------------
- :func:`single` -- one column of a table model at a time: **scikit-learn's
  ``sklearn.inspection.permutation_importance``**, wrapped
  (wrap a validated computation), handed the kept model's predictions through a
  scorer.
- :func:`grouped` -- a **group** of columns (a feature family of a
  ``features`` source, a whole source) permuted together, rows jointly: every
  column of the group takes the same shuffle, so a unit's values of the group
  move as one. The same algorithm as scikit-learn's, written out as a short
  loop because scikit-learn permutes one column at a time: the shuffles are
  drawn exactly as scikit-learn draws them (one seed drawn from ``seed``, the
  same sequence of shuffles for every group, each applied to the columns as
  already shuffled), so a one-column group gives scikit-learn's numbers to the
  last bit (``tests/models/explain/test_permutation.py`` holds it).
- :func:`channels` -- an array model's **channel** (its values and its mask
  together) permuted across units, the same loop over the units of the arrays:
  at the sequence level across every real unit of every sequence, never into
  padding. The channel is shuffled in the arrays themselves and put back
  afterwards, so the arrays are never held twice.

The score, and its interval
---------------------------
``models`` computes no metric. The **score** is lent by the caller: a
function from the model's predictions (rows in the inputs' order, one column
per output, as ``TableModel.predict`` and ``fit.array_outputs`` give them) to a
mapping ``{"score": s, "<draw>": s_b, ...}`` -- the score of the predictions
and its value under each people-resampling draw of ``riseup.analysis``'s
bootstrap, the same draws on every call, **oriented so that greater is
better** (a metric where smaller is better, such as MAE, is negated by the
lender). scikit-learn's algorithm runs on every key at once, so each draw's
loss is the loss of the same shuffles scored on that draw's people: the
interval (:func:`summarise`, its percentile function lent too) is a paired
people-resampling interval of the loss, and the point is the loss over
everyone. A floor or a control reads no input, or ignores it: its losses are
exactly zero, which is the method's check that a model ignoring its inputs
loses nothing.
"""

from __future__ import annotations

import dataclasses
import typing as t

import numpy as np
import pandas as pd

__all__ = [
    "MIN_REPEATS",
    "POINT",
    "Losses",
    "channels",
    "grouped",
    "single",
    "summarise",
]

#: The fewest repeats an importance is computed over.
MIN_REPEATS: int = 10

#: The key of a lent score's value over everyone; every other key is a resampling draw.
POINT: str = "score"

Predict = t.Callable[[t.Any], np.ndarray]
Score = t.Callable[[np.ndarray], t.Mapping[str, float]]


@dataclasses.dataclass(frozen=True)
class Losses:
    """The score lost, per input or group, per repeat: over everyone and under each resampling draw.

    Attributes
    ----------
    names : list of str
        The inputs (columns) or groups, in order.
    point : numpy.ndarray
        ``(n_names, n_repeats)``: the loss of the score over everyone.
    draws : numpy.ndarray
        ``(n_names, n_repeats, n_draws)``: the same shuffles' loss under each draw.
    baseline : float
        The score of the unshuffled predictions, as lent (greater is better).
    """

    names: list[str]
    point: np.ndarray
    draws: np.ndarray
    baseline: float


def _check(n_repeats: int) -> None:
    if int(n_repeats) < MIN_REPEATS:
        raise ValueError(f"permutation importance is computed over at least {MIN_REPEATS} repeats, got {n_repeats}")


def _scored(score: Score, predictions: np.ndarray) -> dict[str, float]:
    out = {str(k): float(v) for k, v in dict(score(predictions)).items()}
    if POINT not in out:
        raise ValueError(f"a lent score gives {POINT!r} (the score over everyone) beside its draws")
    return out


class _Predictor:
    """What scikit-learn's ``permutation_importance`` is handed: a fitted model it may only predict with."""

    def __init__(self, predict: Predict) -> None:
        self.predict = predict

    def fit(self, *args, **kwargs):  # pragma: no cover -- scikit-learn checks that it exists, never calls it
        raise TypeError("a kept model is explained, never fitted")


def _losses(names: list[str], baseline: dict[str, float], permuted: list[list[dict[str, float]]]) -> Losses:
    """:class:`Losses` from the baseline scores and, per name and repeat, the permuted ones."""
    keys = [k for k in baseline if k != POINT]
    n_repeats = len(permuted[0]) if permuted else 0
    base = np.array([baseline[k] for k in keys], dtype="float64")
    point = np.zeros((len(names), n_repeats))
    draws = np.zeros((len(names), n_repeats, len(keys)))
    for i, repeats in enumerate(permuted):
        for r, scores in enumerate(repeats):
            point[i, r] = baseline[POINT] - scores[POINT]
            draws[i, r] = base - np.array([scores[k] for k in keys], dtype="float64")
    return Losses(names=list(names), point=point, draws=draws, baseline=baseline[POINT])


def single(predict: Predict, X: pd.DataFrame, *, score: Score, n_repeats: int, seed: int) -> Losses:
    """Each column of ``X`` permuted on its own: scikit-learn's ``permutation_importance``, wrapped.

    Parameters
    ----------
    predict : callable
        A frame of ``X``'s columns -> the model's predictions, one row per row.
    X : pandas.DataFrame
        The units' inputs, one row per unit, the model's columns in its order.
    score : callable
        The lent score (module docstring).
    n_repeats : int
        Shuffles per column, at least :data:`MIN_REPEATS`.
    seed : int
        scikit-learn's ``random_state``.

    Returns
    -------
    Losses
    """
    from sklearn.inspection import permutation_importance

    _check(n_repeats)
    baseline = _scored(score, predict(X))
    keys = [k for k in baseline if k != POINT]
    if X.shape[1] == 0:  # a model reading no column (a floor): nothing to shuffle
        return Losses(names=[], point=np.zeros((0, n_repeats)), draws=np.zeros((0, n_repeats, len(keys))),
                      baseline=baseline[POINT])
    result = permutation_importance(_Predictor(predict), X, None,
                                    scoring=lambda est, X_, y_: _scored(score, est.predict(X_)),
                                    n_repeats=int(n_repeats), random_state=int(seed))
    point = np.asarray(result[POINT].importances, dtype="float64")
    draws = np.stack([np.asarray(result[k].importances, dtype="float64") for k in keys], axis=-1) if keys else \
        np.zeros((*point.shape, 0))
    return Losses(names=[str(c) for c in X.columns], point=point, draws=draws, baseline=baseline[POINT])


def _seed_of(seed: int) -> int:
    """The seed scikit-learn draws from ``random_state`` for every column's shuffles (its ``random_seed``)."""
    from sklearn.utils import check_random_state

    return int(check_random_state(int(seed)).randint(np.iinfo(np.int32).max + 1))


def _shuffles(n_rows: int, n_repeats: int, seed: int) -> t.Iterator[np.ndarray]:
    """The shuffles one group takes, as scikit-learn draws them for one column: one ``RandomState`` from the drawn
    seed, one index array shuffled in place once per repeat (so each shuffle applies to the values as already
    shuffled)."""
    from sklearn.utils import check_random_state

    state = check_random_state(_seed_of(seed))
    index = np.arange(n_rows)
    for _ in range(int(n_repeats)):
        state.shuffle(index)
        yield index


def grouped(predict: Predict, X: pd.DataFrame, groups: t.Mapping[str, t.Sequence[str]], *, score: Score,
            n_repeats: int, seed: int) -> Losses:
    """Each group's columns permuted together, rows jointly (module docstring).

    Parameters
    ----------
    predict, X, score, n_repeats, seed
        As :func:`single`.
    groups : mapping
        Group name -> its columns of ``X`` (at least one each).

    Raises
    ------
    ValueError
        A group naming no column, or a column ``X`` lacks.
    """
    _check(n_repeats)
    for name, columns in groups.items():
        missing = [c for c in columns if c not in X.columns]
        if not columns or missing:
            raise ValueError(f"group {name!r} names no column, or columns {missing} the inputs lack")
    baseline = _scored(score, predict(X))
    permuted = []
    for name, columns in groups.items():
        shuffled = X.copy()
        repeats = []
        for index in _shuffles(len(X), n_repeats, seed):
            for column in columns:
                values = shuffled[column].iloc[index]
                values.index = shuffled.index
                shuffled[column] = values
            repeats.append(_scored(score, predict(shuffled)))
        permuted.append(repeats)
    return _losses(list(groups), baseline, permuted)


def _move(array: np.ndarray, channel: int, rows: np.ndarray, positions: np.ndarray | None,
          index: np.ndarray) -> None:
    """Channel ``channel`` of each slot ``j`` (a unit, or a sequence's real unit) takes slot ``index[j]``'s, in
    place, in one assignment. Only that channel's slice of the slots is copied, gathered before anything is
    written, so the move is exact whatever ``index`` is, and one that fails leaves the array as it was."""
    if positions is None:
        array[..., channel] = array[index, ..., channel]
    else:
        array[rows, positions, ..., channel] = array[rows[index], positions[index], ..., channel]


def channels(predict: Predict, inputs: t.Any, *, score: Score, n_repeats: int, seed: int) -> Losses:
    """Each channel of an array model's inputs (its values and mask together) permuted across units.

    The channel is shuffled in ``inputs``' own arrays, and put back once its repeats are scored, by the inverse of
    the shuffles applied (a move of whole values, so exact): neither ``values`` nor ``mask`` is ever copied whole,
    only the slice of the one channel being moved, so the memory beyond the inputs is one channel's. They are put
    back also when the model, the score or a move raises (a move that fails leaves its array as it was). Arrays that cannot be written (read-only) are copied, as a
    whole, once per channel.

    Parameters
    ----------
    predict : callable
        ``data.arrays.ArrayInputs`` -> the model's predictions, one row per array row. Handed ``inputs`` itself,
        its channel shuffled: it reads the arrays, and keeps nothing of them past its call.
    inputs : data.arrays.ArrayInputs
        Standardised as the model reads them. At the unit level a channel's
        whole window moves from one unit to another; at the sequence level a
        unit's moves to another real unit of any sequence (padding stays
        padding).
    score, n_repeats, seed
        As :func:`single`.
    """
    _check(n_repeats)
    baseline = _scored(score, predict(inputs))
    if inputs.level == "sequence":
        slots = np.argwhere(inputs.unit_mask)
        rows, positions = slots[:, 0], slots[:, 1]
    else:
        rows, positions = np.arange(len(inputs)), None
    writable = inputs.values.flags.writeable and inputs.mask.flags.writeable
    permuted = []
    for c, _ in enumerate(inputs.channels):
        shuffled = inputs if writable else dataclasses.replace(inputs, values=inputs.values.copy(),
                                                               mask=inputs.mask.copy())
        arrays = (shuffled.values, shuffled.mask)
        # slot j's channel is now slot applied[k][j]'s, as it was before the first move: kept for the values and
        # the mask apart, so a move that fails between the two is undone exactly
        applied = [np.arange(len(rows)), np.arange(len(rows))]
        repeats = []
        try:
            for index in _shuffles(len(rows), n_repeats, seed):
                for k, array in enumerate(arrays):
                    after = applied[k][index]
                    _move(array, c, rows, positions, index)
                    applied[k] = after
                repeats.append(_scored(score, predict(shuffled)))
        finally:
            if writable:
                for k, array in enumerate(arrays):
                    _move(array, c, rows, positions, np.argsort(applied[k]))
        permuted.append(repeats)
    return _losses(list(inputs.channels), baseline, permuted)


def summarise(losses: Losses, *, interval: t.Callable[[np.ndarray], tuple[float, float]]) -> pd.DataFrame:
    """Per input or group: the mean loss over the repeats, and its interval over the draws.

    Parameters
    ----------
    losses : Losses
    interval : callable
        The draws' per-draw mean losses -> ``(low, high)`` (lent: ``riseup.analysis``'s percentile interval).

    Returns
    -------
    pandas.DataFrame
        ``input``, ``value`` (the mean loss over everyone), ``ci_low``, ``ci_high``.
    """
    rows = []
    for i, name in enumerate(losses.names):
        per_draw = losses.draws[i].mean(axis=0) if losses.draws.shape[-1] else np.array([])
        low, high = interval(per_draw) if per_draw.size else (float("nan"), float("nan"))
        rows.append({"input": name, "value": float(losses.point[i].mean()), "ci_low": float(low),
                     "ci_high": float(high)})
    return pd.DataFrame(rows, columns=["input", "value", "ci_low", "ci_high"])
