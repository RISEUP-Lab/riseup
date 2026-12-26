"""A table model's local attributions, as one shape for SHAP and linear, and as rows of the explanation tables.

:class:`Attributions` is what :func:`riseup.models.explain.trees.tree_attributions`
and :func:`riseup.models.explain.linear.linear_attributions` return: one number
per unit, input and output, with the expected value they add up from and the
inputs as the explained estimator read them. :func:`local_rows` turns it into
``attributions.parquet`` rows (axis ``input``) and :func:`mean_abs_rows` into
``importance.parquet`` rows (statistic ``mean_abs``), per input and per group
(a group's attribution for a unit is the sum of its members': SHAP values and
linear terms add).
"""

from __future__ import annotations

import dataclasses
import typing as t

import numpy as np
import pandas as pd

from riseup.models.explain import tables

__all__ = ["Attributions", "local_rows", "mean_abs_rows"]

_KEY = ["participant_id", "window_start", "window_end"]


@dataclasses.dataclass(frozen=True)
class Attributions:
    """Local attributions of a table model's units.

    Attributes
    ----------
    values : numpy.ndarray
        ``(n_units, n_inputs, n_outputs)``: each input's push on each output, for each unit, in :attr:`scale`.
    expected : numpy.ndarray
        ``(n_outputs,)``: what the attributions add up from (SHAP's expected value; a linear model's intercept).
        Each unit's output, in :attr:`scale`, is ``expected + values.sum(axis=1)``.
    inputs : pandas.DataFrame
        The units' inputs as the explained estimator read them (after imputation and scaling where the model's
        pipeline has them), named as the model's columns; NaN where a missing value reached it as missing.
    names : list of str
        The input columns, in order.
    outputs : list of str
        The outputs explained (``fit.output_names``), in order.
    scale : str
        One of ``tables.SCALES``.
    """

    values: np.ndarray
    expected: np.ndarray
    inputs: pd.DataFrame
    names: list[str]
    outputs: list[str]
    scale: str


def local_rows(attributions: Attributions, keys: pd.DataFrame, *, method: str,
               raw_inputs: pd.DataFrame | None = None) -> pd.DataFrame:
    """``attributions.parquet`` rows of axis ``input``: one per unit, input and output.

    Parameters
    ----------
    attributions : Attributions
    keys : pandas.DataFrame
        The units' key (``participant_id``, ``window_start``, ``window_end``), one row per unit in order.
    method : str
        ``"shap"`` or ``"linear"``.
    raw_inputs : pandas.DataFrame, optional
        The values written as ``input_value``: the inputs as the model was handed them (before its own imputation
        and scaling), so a figure colours a unit by the value a reader knows. :attr:`Attributions.inputs` when
        ``None``.
    """
    n, p, k = attributions.values.shape
    shown = attributions.inputs if raw_inputs is None else raw_inputs
    frames = []
    for o, output in enumerate(attributions.outputs):
        for j, name in enumerate(attributions.names):
            frames.append(pd.DataFrame({
                "method": method,
                "participant_id": keys["participant_id"].astype(str).to_numpy(),
                "window_start": keys["window_start"].to_numpy(),
                "window_end": keys["window_end"].to_numpy(),
                "output": output, "input": name, "axis": "input",
                "position": pd.array([pd.NA] * n, dtype="Int64"),
                "value": attributions.values[:, j, o].astype("float64"),
                "input_value": shown[name].to_numpy(dtype="float64"),
                "n_observed": pd.array([pd.NA] * n, dtype="Int64"),
            }))
    if not frames:
        return tables.empty_attributions()
    return pd.concat(frames, ignore_index=True).astype(tables.ATTRIBUTION_DTYPES)[tables.ATTRIBUTION_COLUMNS]


def mean_abs_rows(attributions: Attributions, *, method: str, groups: t.Mapping[str, t.Sequence[str]],
                  n_people: int, round_: str = tables.ROUND_ALL) -> pd.DataFrame:
    """``importance.parquet`` rows of statistic ``mean_abs``: per input, and per group, per output.

    The mean over units of the absolute attribution (SHAP's global importance),
    a group's being the absolute sum of its
    members' per unit. ``round_`` is the rows' ``round`` (``tables.round_label``).
    """
    n, _, _ = attributions.values.shape
    position = {name: j for j, name in enumerate(attributions.names)}
    rows = []
    for o, output in enumerate(attributions.outputs):
        per = attributions.values[:, :, o]
        for name, j in position.items():
            rows.append({"kind": "input", "input": name, "output": output,
                         "value": float(np.abs(per[:, j]).mean()) if n else 0.0})
        for group, members in groups.items():
            summed = per[:, [position[m] for m in members]].sum(axis=1)
            rows.append({"kind": "group", "input": group, "output": output,
                         "value": float(np.abs(summed).mean()) if n else 0.0})
    frame = pd.DataFrame(rows, columns=["kind", "input", "output", "value"])
    frame.insert(0, "method", method)
    frame.insert(4, "statistic", "mean_abs")
    frame.insert(5, "round", round_)
    frame.insert(6, "scale", attributions.scale)
    frame["ci_low"], frame["ci_high"] = np.nan, np.nan
    frame["n_people"], frame["n_units"] = int(n_people), int(n)
    return frame.astype(tables.IMPORTANCE_DTYPES)[tables.IMPORTANCE_COLUMNS]
