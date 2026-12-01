"""The two tables of an explanation run, and their gates.

An explanation run (``runs/explain-<h16>/``, written by ``models.io.runs``)
holds two tables beside its manifest. Each has one declared shape and a gate
that checks it before it is written and after it is read
(:func:`assert_importance`, :func:`assert_attributions`); nothing downstream
restates the check.

``importance.parquet`` -- one row per input or group, method and statistic
--------------------------------------------------------------------------
How much the model relies on an input over **everyone explained**.

- ``method``: :data:`METHODS`, the method that computed the row.
- ``kind``: ``"input"`` (one column of a table model) or ``"group"`` (inputs
  explained together: a feature family of a ``features`` source, a whole
  source, or one channel of an array model; :data:`KINDS`).
- ``input``: the column, or the group's name.
- ``output``: the output explained -- the positive class of a binary task, a
  class of a multiclass one, ``models.schema.REGRESSION_OUTPUT`` for a value
  task -- or :data:`ALL_OUTPUTS` where one number covers every output
  (permutation importance, scored by one metric over all of them).
- ``statistic``: what ``value`` is (:data:`STATISTICS`):
  ``loss_of_score`` (permutation: the score lost when the input is shuffled,
  oriented so that positive means the model relies on it -- the baseline minus
  the permuted score for a metric where greater is better, the permuted minus
  the baseline for one where smaller is better, such as MAE), ``mean_abs``
  (an attribution method: the mean over units of the absolute attribution;
  for a group, of the absolute sum of its members' attributions) or
  ``coefficient`` (a linear model: the signed coefficient on the input
  standardised by the model's own scaler).
- ``scale``: the unit of ``value``: the metric's name for ``loss_of_score``
  (``auroc``, ``mae``), the space attributions are in (:data:`SCALES`:
  ``log_odds``, ``probability``, ``target_units``) for ``mean_abs``,
  ``standardised_input`` for a coefficient.
- ``value``: finite.
- ``ci_low``, ``ci_high``: a people-resampling interval, for
  ``loss_of_score`` only (NaN when no draw was defined); NaN on every other
  row (no interval is computed for an attribution's mean).
- ``n_people``, ``n_units``: the people and units the row is over.

``attributions.parquet`` -- local attributions, one row per unit and input
---------------------------------------------------------------------------
How much each input pushed one unit's prediction. ``axis`` says what a row
sums over (:data:`AXES`):

- ``"input"`` (SHAP and linear, a table model): one row per unit, input and
  output; ``input_value`` the unit's value of the input as the model read it
  (NaN where it was missing); ``position`` and ``n_observed`` null.
- ``"channel"``, ``"hour"``, ``"day"`` (integrated gradients, an array model):
  one unit's attributions for one channel summed over its whole window, over
  the window's days at one hour of the day (``position`` the hour, from 0), or
  over one day's hours (``position`` the day of the window, from 0); never the
  full array. ``n_observed`` counts the observed slots summed, and ``value`` is
  **NaN exactly where ``n_observed`` is 0**: a masked slot (no measurement, a
  gap day) gets no attribution, and the figures blank it.
- ``"person_day_hour"`` (integrated gradients): one person's map, the mean of
  their units' attributions at each day of the window and hour of the day
  (``position`` = day x slots per day + hour) for one channel, over the units
  that observed that slot (``n_observed``); ``window_start`` and
  ``window_end`` null (a person, not a unit).

Both tables are individual-level: they stay in the run, under the
governed perimeter.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from riseup.models import schema

__all__ = [
    "ALL_OUTPUTS",
    "ATTRIBUTION_AXES_IG",
    "ATTRIBUTION_COLUMNS",
    "ATTRIBUTION_DTYPES",
    "ATTRIBUTION_KEY",
    "AXES",
    "IMPORTANCE_COLUMNS",
    "IMPORTANCE_DTYPES",
    "IMPORTANCE_KEY",
    "KINDS",
    "METHODS",
    "SCALES",
    "STATISTICS",
    "assert_attributions",
    "assert_importance",
    "empty_attributions",
    "empty_importance",
]

#: The methods, as the runner's ``--methods`` names them.
METHODS: tuple[str, ...] = ("permutation", "shap", "linear", "integrated_gradients")

#: What an importance row is about: one input column, or a group of inputs explained together.
KINDS: tuple[str, ...] = ("input", "group")

#: What an importance row's ``value`` is (module docstring).
STATISTICS: tuple[str, ...] = ("loss_of_score", "mean_abs", "coefficient")

#: The spaces an attribution is in: a classifier's log-odds (a boosted tree model's raw output), a probability
#: (a forest's, an array network's), a value task's number in the target's own units.
SCALES: tuple[str, ...] = ("log_odds", "probability", "target_units")

#: The ``scale`` of a linear model's coefficient.
COEFFICIENT_SCALE: str = "standardised_input"

#: ``output`` of a row one number covers every output of (permutation importance, scored over all of them).
ALL_OUTPUTS: str = "*"

IMPORTANCE_COLUMNS: list[str] = ["method", "kind", "input", "output", "statistic", "scale", "value", "ci_low",
                                 "ci_high", "n_people", "n_units"]
IMPORTANCE_DTYPES: dict[str, str] = {
    "method": "string", "kind": "string", "input": "string", "output": "string", "statistic": "string",
    "scale": "string", "value": "float64", "ci_low": "float64", "ci_high": "float64", "n_people": "int64",
    "n_units": "int64",
}
IMPORTANCE_KEY: list[str] = ["method", "kind", "input", "output", "statistic"]

#: What an attribution row sums over (module docstring).
AXES: tuple[str, ...] = ("input", "channel", "hour", "day", "person_day_hour")
#: The axes integrated gradients writes.
ATTRIBUTION_AXES_IG: tuple[str, ...] = ("channel", "hour", "day", "person_day_hour")

ATTRIBUTION_COLUMNS: list[str] = ["method", "participant_id", "window_start", "window_end", "output", "input",
                                  "axis", "position", "value", "input_value", "n_observed"]
ATTRIBUTION_DTYPES: dict[str, str] = {
    "method": "string", "participant_id": "string", "window_start": "datetime64[ns]",
    "window_end": "datetime64[ns]", "output": "string", "input": "string", "axis": "string", "position": "Int64",
    "value": "float64", "input_value": "float64", "n_observed": "Int64",
}
ATTRIBUTION_KEY: list[str] = ["method", "participant_id", "window_start", "window_end", "output", "input", "axis",
                              "position"]

#: The methods writing each axis.
_AXIS_METHODS: dict[str, tuple[str, ...]] = {
    "input": ("shap", "linear"),
    "channel": ("integrated_gradients",), "hour": ("integrated_gradients",), "day": ("integrated_gradients",),
    "person_day_hour": ("integrated_gradients",),
}


def empty_importance() -> pd.DataFrame:
    """An importance table with no row, on the contract."""
    return pd.DataFrame({c: pd.Series(dtype=d) for c, d in IMPORTANCE_DTYPES.items()})[IMPORTANCE_COLUMNS]


def empty_attributions() -> pd.DataFrame:
    """An attributions table with no row, on the contract."""
    return pd.DataFrame({c: pd.Series(dtype=d) for c, d in ATTRIBUTION_DTYPES.items()})[ATTRIBUTION_COLUMNS]


def _vocabulary(df: pd.DataFrame, column: str, allowed: tuple[str, ...], table: str) -> None:
    stray = sorted(set(df[column].dropna().astype(str)) - set(allowed))
    if stray:
        raise schema.SchemaError(f"{table}: {column} holds {stray}; it is one of {list(allowed)}")


def _no_nulls(df: pd.DataFrame, columns: list[str], table: str) -> None:
    for column in columns:
        n = int(df[column].isna().sum())
        if n:
            raise schema.SchemaError(f"{table}: {column!r} has {n} null value(s); it is populated on every row")


def assert_importance(df: pd.DataFrame) -> None:
    """``importance.parquet``'s gate (module docstring).

    Raises
    ------
    models.schema.SchemaError
        Columns or dtypes off the contract; a null where a value belongs; a
        word outside its vocabulary; a value that is not finite; an interval
        on a row whose statistic has none, or half an interval; a row twice.
    """
    table = "importance"
    schema._assert_frame(df, IMPORTANCE_COLUMNS, IMPORTANCE_DTYPES, table)
    _no_nulls(df, [c for c in IMPORTANCE_COLUMNS if c not in ("ci_low", "ci_high")], table)
    schema._assert_unique(df, IMPORTANCE_KEY, table)
    _vocabulary(df, "method", METHODS, table)
    _vocabulary(df, "kind", KINDS, table)
    _vocabulary(df, "statistic", STATISTICS, table)
    if df.empty:
        return
    if not np.isfinite(df["value"].to_numpy(dtype="float64")).all():
        raise schema.SchemaError(f"{table}: a value is not finite")
    low, high = df["ci_low"].isna(), df["ci_high"].isna()
    if (low != high).any():
        raise schema.SchemaError(f"{table}: {int((low != high).sum())} row(s) hold half an interval")
    scored = (df["statistic"] == "loss_of_score").to_numpy(dtype=bool)
    if (~low.to_numpy(dtype=bool) & ~scored).any():
        raise schema.SchemaError(f"{table}: an interval is computed for loss_of_score rows only (permutation)")
    if ((df["statistic"] == "loss_of_score") != (df["method"] == "permutation")).any():
        raise schema.SchemaError(f"{table}: loss_of_score is permutation's statistic, and permutation's only")
    attributed = (df["statistic"] == "mean_abs").to_numpy(dtype=bool)
    _vocabulary(df.loc[attributed], "scale", SCALES, table)
    if (df.loc[df["statistic"] == "coefficient", "scale"] != COEFFICIENT_SCALE).any():
        raise schema.SchemaError(f"{table}: a coefficient's scale is {COEFFICIENT_SCALE!r}")
    if ((df["n_people"] < 0) | (df["n_units"] < df["n_people"])).any():
        raise schema.SchemaError(f"{table}: n_people is at least 0 and n_units at least n_people")


def assert_attributions(df: pd.DataFrame) -> None:
    """``attributions.parquet``'s gate (module docstring).

    Raises
    ------
    models.schema.SchemaError
        Columns or dtypes off the contract; an axis another method writes; a
        window, position or count present or absent against its axis; a value
        not finite where something was observed, or not NaN where nothing was;
        identifiers that are not path-safe; a row twice.
    """
    table = "attributions"
    schema._assert_frame(df, ATTRIBUTION_COLUMNS, ATTRIBUTION_DTYPES, table)
    _no_nulls(df, ["method", "participant_id", "output", "input", "axis"], table)
    schema._assert_unique(df, ATTRIBUTION_KEY, table)
    schema._assert_ids(df, table)
    _vocabulary(df, "method", METHODS, table)
    _vocabulary(df, "axis", AXES, table)
    if df.empty:
        return
    for axis, methods in _AXIS_METHODS.items():
        rows = df.loc[df["axis"] == axis]
        if rows.empty:
            continue
        stray = sorted(set(rows["method"].astype(str)) - set(methods))
        if stray:
            raise schema.SchemaError(f"{table}: axis {axis!r} is written by {list(methods)}, not {stray}")
        windowed = axis != "person_day_hour"
        if windowed and (rows["window_start"].isna() | rows["window_end"].isna()).any():
            raise schema.SchemaError(f"{table}: axis {axis!r} is a unit's: its rows carry their window")
        if not windowed and (rows["window_start"].notna() | rows["window_end"].notna()).any():
            raise schema.SchemaError(f"{table}: axis {axis!r} is a person's: its rows carry no window")
        if windowed and (rows["window_end"] <= rows["window_start"]).any():
            raise schema.SchemaError(f"{table}: a window ends at or before it starts")
        positioned = axis in ("hour", "day", "person_day_hour")
        if positioned and (rows["position"].isna() | (rows["position"] < 0)).any():
            raise schema.SchemaError(f"{table}: axis {axis!r} gives every row a position, from 0")
        if not positioned and rows["position"].notna().any():
            raise schema.SchemaError(f"{table}: axis {axis!r} has no position")
        values = rows["value"].to_numpy(dtype="float64")
        if axis == "input":
            if rows["n_observed"].notna().any():
                raise schema.SchemaError(f"{table}: axis 'input' counts no observed slot")
            if not np.isfinite(values).all():
                raise schema.SchemaError(f"{table}: an attribution of axis 'input' is not finite")
            continue
        if rows["input_value"].notna().any():
            raise schema.SchemaError(f"{table}: axis {axis!r} carries no input value")
        observed = rows["n_observed"]
        if observed.isna().any() or (observed < 0).any():
            raise schema.SchemaError(f"{table}: axis {axis!r} counts the observed slots on every row, from 0")
        none = (observed == 0).to_numpy(dtype=bool)
        if (~np.isnan(values[none])).any():
            raise schema.SchemaError(f"{table}: a cell with no observed slot gets no attribution (NaN)")
        if not np.isfinite(values[~none]).all():
            raise schema.SchemaError(f"{table}: an attribution over observed slots is not finite")
