"""The perturbation test, as a reusable pattern.

**The rule it holds:** a model that reads no labels (``ModelSpec.needs_labels`` false) gives the same
predictions whatever the labels are, and its fit receives no target. Any label-free model a later
task adds (a clustering model, a novelty detector) is held to it by calling :func:`assert_label_free`
with a function that fits it once on given units and returns its predictions.

:func:`register_test_model` registers a model **for the duration of a test** (never in
``registry.MODELS`` for good): a table model whose estimator records what its fit was handed.
"""

from __future__ import annotations

import contextlib
import typing as t

import numpy as np
import pandas as pd

from riseup.models import registry
from riseup.models.tabular import models as table_models
from riseup.models.tasks import units as task_units

#: What the label-free test model's fits were handed, one entry per fit: the ``y`` it got and its columns.
SEEN: list[dict[str, t.Any]] = []

#: The test-only model's registry key.
LABEL_FREE_KEY: str = "label_free_centroid"


class _Centroid:
    """A label-free estimator: its score is the distance of a row from the mean of the rows it was fitted on."""

    def fit(self, X, *args, **kwargs):
        SEEN.append({"y": args[0] if args else kwargs.get("y"), "columns": list(getattr(X, "columns", [])),
                     "n_rows": int(len(X))})
        self.mean_ = np.nanmean(np.asarray(X, dtype="float64"), axis=0)
        return self

    def decision_function(self, X):
        values = np.asarray(X, dtype="float64")
        return np.sqrt(np.nansum((values - self.mean_) ** 2, axis=1))


def centroid_model() -> table_models.TableModel:
    """The test-only label-free table model (a score per row: the distance from the fit rows' mean)."""
    return table_models.TableModel(key=LABEL_FREE_KEY, params={}, make=lambda seed: _Centroid(),
                                   output_kind="score", accepts_weights=False)


@contextlib.contextmanager
def register_test_model():
    """Register :func:`centroid_model` under :data:`LABEL_FREE_KEY` for the ``with`` block only."""
    entry = registry.Entry(
        key=LABEL_FREE_KEY, builder="tests.models._perturbation:centroid_model",
        summary="test only: the distance from the fit rows' mean; reads no labels",
        spec=registry.ModelSpec(objectives=(), needs_labels=False, input_kind="table", level="unit",
                                accepts_weights=False, params_model=None, task_kinds=("binary",),
                                output_kind="score"),
        requires=(), params=())
    registry.MODELS.register(entry)
    SEEN.clear()
    try:
        yield entry
    finally:
        registry.MODELS._entries.pop(LABEL_FREE_KEY, None)
        SEEN.clear()


def relabelled(units: pd.DataFrame, *, seed: int = 0) -> pd.DataFrame:
    """``units`` with **every** label changed: each class swapped for another, each value moved (a permutation
    of the people's targets that sends none to itself where it can)."""
    out = units.copy()
    if "target" in out.columns:
        names = sorted(out["target"].dropna().astype(str).unique())
        swap = dict(zip(names, names[1:] + names[:1]))
        out["target"] = out["target"].astype(str).map(swap).astype(units["target"].dtype)
        out["label_state"] = out["target"].astype(str).map(lambda c: f"{c}_relabelled").astype(
            units["label_state"].dtype)
    if "target_value" in out.columns:
        rng = np.random.default_rng(seed)
        out["target_value"] = out["target_value"].to_numpy() + rng.normal(10, 1, len(out))
    return out


def assert_label_free(fit_once: t.Callable[[pd.DataFrame], pd.DataFrame], units: pd.DataFrame) -> None:
    """The perturbation test: predictions unchanged when every label changes, and no target reached the fit.

    Parameters
    ----------
    fit_once : callable
        ``fit_once(units) -> predictions``: fits the model on ``units`` (the fit and selection parts with their
        targets, as a labelled task hands them) and returns its predictions table
        (``models.schema.PREDICTION_COLUMNS``).
    units : pandas.DataFrame
        A units table.
    """
    SEEN.clear()
    first = fit_once(units)
    seen_first = list(SEEN)
    second = fit_once(relabelled(units))
    key = ["participant_id", "window_start", "window_end", "output"]
    a = first.drop(columns="run_id").sort_values(key).reset_index(drop=True)
    b = second.drop(columns="run_id").sort_values(key).reset_index(drop=True)
    pd.testing.assert_frame_equal(a, b)
    assert seen_first, "the label-free model was never fitted"
    every = set(task_units.TARGET_COLUMNS["classes"]) | set(task_units.TARGET_COLUMNS["value"])
    for fitted in SEEN:
        assert fitted["y"] is None, "a target reached the label-free model's fit"
        assert not (set(fitted["columns"]) & every), f"a target column reached its fit: {fitted['columns']}"
