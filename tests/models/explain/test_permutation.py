"""Permutation importance.

What it pins, on inputs whose answers are known (``_known``):

- the one column a label depends on ranks first, and every other column's
  people-resampling interval covers zero, through a tree model and a linear one;
- a one-column group gives scikit-learn's ``permutation_importance`` numbers to the
  last bit (the grouped loop is scikit-learn's algorithm), and a group's columns
  move together, rows jointly;
- a floor loses exactly nothing, and its interval is zero: the check on the method;
- an array model's channel is permuted with its mask, across units, and at the
  sequence level never into padding;
- a value task's score (minus the MAE) reads the same way;
- fewer than ten repeats are refused;
- the count of predictions the dry run estimates and the progress bar runs to is
  the number made.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd
import pytest

from riseup.models import registry
from riseup.models.explain import permutation
from tests.models.explain import _known

pytest.importorskip("sklearn")


def _fitted(key: str, X: pd.DataFrame, y: np.ndarray, **params):
    model = registry.MODELS.build(key, **params)
    regression = model.output_kind == "regression"
    return model.fit(X, y, n_classes=0 if regression else 2, seed=0)


@pytest.mark.parametrize("key, params", [("hgb", {"max_iter": 30}), ("logreg", {})])
def test_the_one_feature_the_label_depends_on_ranks_first_and_the_others_cover_zero(key, params):
    # Explained on people the model was not fitted on: in sample, a tree also leans on the noise it fitted.
    model = _fitted(key, *_known.one_feature(seed=1), **params)
    X, y = _known.one_feature(seed=11)
    losses = permutation.single(model.predict, X, score=_known.lent_auroc(y), n_repeats=10, seed=0)
    table = permutation.summarise(losses, interval=_known.interval).set_index("input")
    assert table["value"].idxmax() == "signal"
    assert table.loc["signal", "ci_low"] > 0.2
    for column in _known.COLUMNS[1:]:
        assert table.loc[column, "ci_low"] <= 0.0 <= table.loc[column, "ci_high"], (column, table.loc[column])


def test_a_one_column_group_is_scikit_learns_permutation_to_the_bit():
    X, y = _known.one_feature(seed=2, missing=True)
    model = _fitted("hgb", X, y, max_iter=20)
    score = _known.lent_auroc(y, n_draws=7)
    single = permutation.single(model.predict, X, score=score, n_repeats=10, seed=3)
    grouped = permutation.grouped(model.predict, X, {c: [c] for c in X.columns}, score=score, n_repeats=10, seed=3)
    assert grouped.names == single.names
    np.testing.assert_array_equal(grouped.point, single.point)
    np.testing.assert_array_equal(grouped.draws, single.draws)
    assert grouped.baseline == single.baseline


def test_a_groups_columns_take_one_shuffle_rows_jointly():
    X, _ = _known.one_feature(n=60, seed=3)
    X["twin"] = X["signal"] * 10.0
    seen = []

    def predict(frame: pd.DataFrame) -> np.ndarray:
        seen.append(frame.copy())
        return np.column_stack([np.zeros(len(frame)), frame["signal"].to_numpy()])

    y = (X["signal"] > 0).to_numpy(dtype="int64")
    permutation.grouped(predict, X, {"pair": ["signal", "twin"]}, score=_known.lent_auroc(y, n_draws=3),
                        n_repeats=10, seed=0)
    shuffled = seen[1:]
    assert len(shuffled) == 10
    for frame in shuffled:
        np.testing.assert_allclose(frame["twin"], frame["signal"] * 10.0)  # the pair moved together
        assert not np.array_equal(frame["signal"].to_numpy(), X["signal"].to_numpy())
        np.testing.assert_array_equal(frame["noise_a"], X["noise_a"])  # a column outside the group never moves


def test_a_floor_loses_nothing_and_its_interval_is_zero():
    X, y = _known.one_feature(seed=4)
    model = _fitted("dummy_prior", X, y)
    losses = permutation.single(model.predict, X, score=_known.lent_auroc(y), n_repeats=10, seed=0)
    table = permutation.summarise(losses, interval=_known.interval)
    assert (table["value"] == 0.0).all() and (table["ci_low"] == 0.0).all() and (table["ci_high"] == 0.0).all()


def test_a_model_reading_no_column_has_nothing_to_permute():
    X, y = _known.one_feature(seed=5)
    model = _fitted("dummy_prior", X, y)
    empty = X[[]]
    losses = permutation.single(model.predict, empty, score=_known.lent_auroc(y), n_repeats=10, seed=0)
    assert losses.names == [] and permutation.summarise(losses, interval=_known.interval).empty


def test_a_value_task_reads_the_loss_of_minus_its_mae():
    model = _fitted("ridge", *_known.linear_values(n=600))
    X, y = _known.linear_values(n=600, seed=1)
    losses = permutation.single(model.predict, X, score=_known.lent_mae(y), n_repeats=10, seed=0)
    table = permutation.summarise(losses, interval=_known.interval).set_index("input")
    assert table["value"].idxmax() == "signal" and table.loc["signal", "ci_low"] > 0
    assert table.loc["noise_b", "ci_low"] <= 0.0 <= table.loc["noise_b", "ci_high"]


def test_fewer_than_ten_repeats_are_refused():
    X, y = _known.one_feature(n=50)
    with pytest.raises(ValueError, match="at least 10"):
        permutation.single(lambda f: np.zeros((len(f), 2)), X, score=_known.lent_auroc(y), n_repeats=9, seed=0)


@pytest.mark.parametrize("columns, groups", [(["signal", "noise_a", "noise_b"], {"a": ["signal"], "b": ["noise_a", "noise_b"]}),
                                             (["signal", "noise_a"], {}), ([], {})])
def test_the_count_the_progress_bar_and_the_estimate_use_is_the_predictions_made(columns, groups):
    from riseup.models import explanations

    X, y = _known.one_feature(seed=6)
    calls = []
    score = _known.lent_auroc(y)
    counted = lambda proba: (calls.append(1), score(proba))[1]  # noqa: E731
    predict = lambda f: np.full((len(f), 2), 0.5)  # noqa: E731
    permutation.single(predict, X[columns], score=counted, n_repeats=10, seed=0)
    if groups:
        permutation.grouped(predict, X[columns], groups, score=counted, n_repeats=10, seed=0)
    assert len(calls) == explanations._permutation_predictions("table", len(columns), len(groups), 10)


# --- arrays ---------------------------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class _Arrays:
    """What ``permutation.channels`` reads of ``data.arrays.ArrayInputs``."""

    level: str
    values: np.ndarray
    mask: np.ndarray
    channels: tuple[str, ...]
    unit_mask: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self.values)


def test_a_channel_moves_with_its_mask_and_only_the_channel_the_model_reads_matters():
    rng = np.random.default_rng(0)
    n = 120
    values = rng.normal(size=(n, 2, 24, 2)).astype("float32")
    mask = rng.random(size=values.shape) > 0.1
    values[~mask] = 0.0  # as data.arrays fills an unobserved slot
    y = (values[..., 0].mean(axis=(1, 2)) > 0).astype("int64")
    calls = []

    def predict(inputs) -> np.ndarray:
        calls.append(inputs)
        s = inputs.values[..., 0].mean(axis=(1, 2))  # reads channel 0 only
        return np.column_stack([1 - s, s])

    inputs = _Arrays(level="unit", values=values, mask=mask, channels=("steps", "hr_avg"))
    losses = permutation.channels(predict, inputs, score=_known.lent_auroc(y), n_repeats=10, seed=0)
    table = permutation.summarise(losses, interval=_known.interval).set_index("input")
    assert table.loc["steps", "ci_low"] > 0.2 and table.loc["hr_avg", "value"] == 0.0
    from riseup.models import explanations

    assert len(calls) == explanations._permutation_predictions("array", 0, 2, 10)  # the progress bar's total
    first, second = calls[1:11], calls[11:]
    for shuffled, other in [(s, 1) for s in first] + [(s, 0) for s in second]:
        moved = 1 - other
        # A channel's values and mask move together: still zero exactly where unobserved, as whole units' windows.
        assert (shuffled.values[..., moved][~shuffled.mask[..., moved]] == 0).all()
        assert sorted(map(bytes, shuffled.mask[..., moved])) == sorted(map(bytes, mask[..., moved]))
        # The other channel never moves.
        np.testing.assert_array_equal(shuffled.values[..., other], values[..., other])


def test_a_sequence_channel_moves_between_real_units_and_never_into_padding():
    rng = np.random.default_rng(1)
    n, max_units = 30, 3
    values = rng.normal(size=(n, max_units, 1, 24, 2)).astype("float32")
    unit_mask = np.ones((n, max_units), dtype=bool)
    unit_mask[::2, 2] = False
    values[~unit_mask] = 0.0
    mask = np.broadcast_to(unit_mask[:, :, None, None, None], values.shape).copy()
    y = (values[:, 0, ..., 0].mean(axis=(1, 2)) > 0).astype("int64")
    calls = []

    def predict(inputs) -> np.ndarray:
        calls.append(inputs)
        s = inputs.values[:, 0, ..., 0].mean(axis=(1, 2))
        return np.column_stack([1 - s, s])

    inputs = _Arrays(level="sequence", values=values, mask=mask, channels=("steps", "hr_avg"), unit_mask=unit_mask)
    permutation.channels(predict, inputs, score=_known.lent_auroc(y), n_repeats=10, seed=0)
    for shuffled in calls[1:]:
        assert not shuffled.mask[~unit_mask].any() and (shuffled.values[~unit_mask] == 0).all()
        assert shuffled.mask[unit_mask].all()
