"""The three tables of an explanation run, and their gates.

An explanation run (``runs/explain-<h16>/``, written by ``models.io.runs``)
holds three tables beside its manifest. Each has one declared shape and a gate
that checks it before it is written and after it is read
(:func:`assert_importance`, :func:`assert_attributions`,
:func:`assert_effects`); nothing downstream restates the check.

Rounds
------
An explanation reads one model on one set of units (a **piece**), or several
models each on the units it held out (a **pooled** explanation: each outer
round's model on its own part). ``round`` says which reading a row is:
:data:`ROUND_ALL` (``"all"``) on the pooled reading, the headline, and the outer
part as a string (:func:`round_label`: ``"0"``, ``"1"``, ...) on one round's own.
A single piece writes ``"all"`` rows only.

``importance.parquet`` -- one row per input or group, method, statistic and round
--------------------------------------------------------------------------------
How much the model relies on an input over **everyone explained**.

- ``method``: :data:`METHODS`, the method that computed the row; never
  ``ale``, whose rows are effects.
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
  for a group, of the absolute sum of its members' attributions; occlusion's
  rows are one per channel, a group, in probability or the target's units)
  or ``coefficient`` (a linear model: the signed coefficient on the input
  standardised by the model's own scaler).
- ``round``: :data:`ROUND_ALL` or an outer part (module section *Rounds*);
  every key holding a round's row holds its ``"all"`` row. A pooled row's
  value is the mean of its rounds' values.
- ``scale``: the unit of ``value``: the metric's name for ``loss_of_score``
  (``auroc``, ``mae``), the space attributions are in (:data:`SCALES`:
  ``log_odds``, ``probability``, ``target_units``) for ``mean_abs``,
  ``standardised_input`` for a coefficient.
- ``value``: finite.
- ``ci_low``, ``ci_high``: a people-resampling interval, for
  ``loss_of_score`` only (NaN when no draw was defined); NaN on every other
  row (no interval is computed for an attribution's mean).
- ``n_people``, ``n_units``: the people and units the row is over (a pooled
  row's, the sums over its rounds).

``attributions.parquet`` -- local attributions, one row per unit and input
---------------------------------------------------------------------------
How much each input pushed one unit's prediction. ``axis`` says what a row
sums over (:data:`AXES`):

- ``"input"`` (SHAP and linear, a table model): one row per unit, input and
  output; ``input_value`` the unit's value of the input as the model read it
  (NaN where it was missing); ``position`` and ``n_observed`` null.
- ``"channel"``, ``"hour"``, ``"day"`` (integrated gradients and occlusion, an
  array model): one unit's attributions for one channel summed over its whole
  window, over the window's days at one hour of the day (``position`` the
  hour, from 0), or over one day's hours (``position`` the day of the window,
  from 0); never the full array. ``n_observed`` counts the observed slots
  summed, and ``value`` is **NaN exactly where ``n_observed`` is 0**: a masked
  slot (no measurement, a gap day) gets no attribution, and the figures blank
  it.
- ``"person_day_hour"`` (integrated gradients): one person's map, the mean of
  their units' attributions at each day of the window and hour of the day
  (``position`` = day x slots per day + hour) for one channel, over the units
  that observed that slot (``n_observed``); ``window_start`` and
  ``window_end`` null (a person, not a unit).

``effects.parquet`` -- feature effects, one row per curve and grid point
------------------------------------------------------------------------
How the prediction moves with one input of a table model, on a grid of the
input's values shared by every curve of the input (:data:`EFFECT_COLUMNS`):

- ``method``: :data:`EFFECT_METHODS`: ``ale`` (accumulated local effects, a
  curve over everyone explained; ``round`` ``"all"``, plus each round's own
  curve when pooled) or ``ice`` (one unit's centred line; ``round`` the unit's
  round, ``"all"`` for a single piece).
- ``input``: the column; ``output``: as ``importance.parquet``'s, never
  :data:`ALL_OUTPUTS`.
- ``participant_id``, ``window_start``, ``window_end``: an ICE line's unit;
  null on an ALE row.
- ``position``: the grid point, from 0; ``x``: the input's value there, in its
  own units, strictly increasing with ``position``.
- ``value``: the centred effect, in ``scale`` (:data:`EFFECT_SCALES`).
- ``spread``: an ALE row's standard deviation of the local effects in the bin
  ending at this point (NaN at position 0); NaN on an ICE row.
- ``n_units``: an ALE row's units in the bin ending at this point (null at
  position 0); null on an ICE row.

Every (``input``, ``output``) holding an effect row holds its pooled ALE curve
(``round`` ``"all"``). A run without effects writes the empty table.

The tables are individual-level: they stay in the run, under the
governed perimeter.

``manifest.json`` -- the fields a reader relies on
--------------------------------------------------
Beside the tables, a reader of an explanation (``experiments.readers``) relies
on these fields of its manifest (:data:`MANIFEST_FIELDS`), gated where it
enters by :func:`assert_manifest`: ``contract`` (the version of what the run
wrote, ``models.explain.explanations.CONTRACT``), ``explanandum``
(``models.explain.explanations.EXPLANANDA``), ``control`` (a control's name, or null),
``reproduced`` (``true``, ``false`` or null), ``pieces`` (one per model read:
its ``round``, ``part``, counts, reproduction error, whether its model was
fitted again, its checksum), ``sample`` (``max_people``, and the people
sampled per piece, keyed as the pieces' rounds), ``checks`` (the largest
additivity, completeness and reproduction errors, permutation's baseline,
SHAP's expected values, and each round's under ``rounds`` when pooled;
written when the run is complete, absent from a run still running or stopped
part-way) and ``effects`` (null, or the rule that chose
ALE's inputs and, per input, its units missing and its rounds without a
curve).
"""

from __future__ import annotations

import numbers
import re
import typing as t

import numpy as np
import pandas as pd

from riseup.models import schema

__all__ = [
    "ALL_OUTPUTS",
    "EFFECT_COLUMNS",
    "EFFECT_DTYPES",
    "EFFECT_KEY",
    "EFFECT_METHODS",
    "EFFECT_SCALES",
    "ATTRIBUTION_AXES_IG",
    "ATTRIBUTION_COLUMNS",
    "ATTRIBUTION_DTYPES",
    "ATTRIBUTION_KEY",
    "AXES",
    "IMPORTANCE_COLUMNS",
    "IMPORTANCE_DTYPES",
    "IMPORTANCE_KEY",
    "KINDS",
    "MANIFEST_FIELDS",
    "METHODS",
    "ROUND_ALL",
    "SCALES",
    "STATISTICS",
    "assert_attributions",
    "assert_effects",
    "assert_importance",
    "assert_piece_importance",
    "assert_manifest",
    "empty_attributions",
    "empty_effects",
    "empty_importance",
    "round_label",
]

#: The methods, as the runner's ``--methods`` names them. ``ale`` writes no importance or attribution row: its
#: rows are ``effects.parquet``'s.
METHODS: tuple[str, ...] = ("permutation", "shap", "linear", "integrated_gradients", "ale", "occlusion")

#: The methods whose rows are effects, never importance or attributions.
_EFFECT_ONLY_METHODS: tuple[str, ...] = ("ale",)

#: ``round`` of a pooled row, the headline (and of every row of a single piece): the results tables' own word.
ROUND_ALL: str = schema.FOLD_ALL

#: A ``round``: :data:`ROUND_ALL`, or an outer part as ``str(int(part))``.
_ROUND_PATTERN = re.compile(r"^(?:0|[1-9][0-9]*)$")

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

#: The scales of occlusion's importance rows: a block's removal moves the output the predictions report.
_OCCLUSION_SCALES: tuple[str, ...] = ("probability", "target_units")

IMPORTANCE_COLUMNS: list[str] = ["method", "kind", "input", "output", "statistic", "round", "scale", "value",
                                 "ci_low", "ci_high", "n_people", "n_units"]
IMPORTANCE_DTYPES: dict[str, str] = {
    "method": "string", "kind": "string", "input": "string", "output": "string", "statistic": "string",
    "round": "string", "scale": "string", "value": "float64", "ci_low": "float64", "ci_high": "float64",
    "n_people": "int64", "n_units": "int64",
}
IMPORTANCE_KEY: list[str] = ["method", "kind", "input", "output", "statistic", "round"]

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
    "channel": ("integrated_gradients", "occlusion"), "hour": ("integrated_gradients", "occlusion"),
    "day": ("integrated_gradients", "occlusion"),
    "person_day_hour": ("integrated_gradients",),
}

#: The methods of ``effects.parquet``: accumulated local effects (a curve over everyone) and centred individual
#: conditional expectation (one unit's line).
EFFECT_METHODS: tuple[str, ...] = ("ale", "ice")
#: The spaces an effect is in: the output the predictions report.
EFFECT_SCALES: tuple[str, ...] = ("probability", "target_units")

EFFECT_COLUMNS: list[str] = ["method", "round", "input", "output", "participant_id", "window_start", "window_end",
                             "position", "x", "value", "spread", "scale", "n_units"]
EFFECT_DTYPES: dict[str, str] = {
    "method": "string", "round": "string", "input": "string", "output": "string", "participant_id": "string",
    "window_start": "datetime64[ns]", "window_end": "datetime64[ns]", "position": "Int64", "x": "float64",
    "value": "float64", "spread": "float64", "scale": "string", "n_units": "Int64",
}
EFFECT_KEY: list[str] = ["method", "round", "input", "output", "participant_id", "window_start", "window_end",
                         "position"]
#: One curve: an effect row's key but its grid point.
_CURVE: list[str] = EFFECT_KEY[:-1]
_UNIT: list[str] = ["participant_id", "window_start", "window_end"]


def round_label(part: int | None) -> str:
    """A row's ``round``: the outer part as ``str(int(part))``, or :data:`ROUND_ALL` for ``None`` (a single piece,
    or the pooled reading)."""
    return ROUND_ALL if part is None else str(int(part))


def empty_importance() -> pd.DataFrame:
    """An importance table with no row, on the contract."""
    return pd.DataFrame({c: pd.Series(dtype=d) for c, d in IMPORTANCE_DTYPES.items()})[IMPORTANCE_COLUMNS]


def empty_attributions() -> pd.DataFrame:
    """An attributions table with no row, on the contract."""
    return pd.DataFrame({c: pd.Series(dtype=d) for c, d in ATTRIBUTION_DTYPES.items()})[ATTRIBUTION_COLUMNS]


def empty_effects() -> pd.DataFrame:
    """An effects table with no row, on the contract: what a run without effects writes."""
    return pd.DataFrame({c: pd.Series(dtype=d) for c, d in EFFECT_DTYPES.items()})[EFFECT_COLUMNS]


def _vocabulary(df: pd.DataFrame, column: str, allowed: tuple[str, ...], table: str) -> None:
    stray = sorted(set(df[column].dropna().astype(str)) - set(allowed))
    if stray:
        raise schema.SchemaError(f"{table}: {column} holds {stray}; it is one of {list(allowed)}")


def _rounds(df: pd.DataFrame, table: str) -> None:
    """Every ``round`` is :data:`ROUND_ALL` or an outer part written as ``str(int(part))``."""
    values = df["round"].dropna().astype(str)
    stray = sorted({v for v in values.unique() if v != ROUND_ALL and not _ROUND_PATTERN.fullmatch(v)})
    if stray:
        raise schema.SchemaError(f"{table}: round holds {stray}; it is {ROUND_ALL!r} or an outer part (0, 1, ...)")


def _effect_only(df: pd.DataFrame, table: str) -> None:
    stray = sorted(set(df["method"].dropna().astype(str)) & set(_EFFECT_ONLY_METHODS))
    if stray:
        raise schema.SchemaError(f"{table}: method(s) {stray} write effects.parquet's rows, never {table} rows")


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
        word outside its vocabulary (an effect method's row among them); a
        round that is neither ``"all"`` nor an outer part, or a round's row
        without its ``"all"`` row; a value that is not finite; an interval on
        a row whose statistic has none, or half an interval; an occlusion row
        off its shape; a row twice.
    """
    table = "importance"
    schema._assert_frame(df, IMPORTANCE_COLUMNS, IMPORTANCE_DTYPES, table)
    _no_nulls(df, [c for c in IMPORTANCE_COLUMNS if c not in ("ci_low", "ci_high")], table)
    schema._assert_unique(df, IMPORTANCE_KEY, table)
    _vocabulary(df, "method", METHODS, table)
    _effect_only(df, table)
    _vocabulary(df, "kind", KINDS, table)
    _vocabulary(df, "statistic", STATISTICS, table)
    _rounds(df, table)
    if df.empty:
        return
    base = [c for c in IMPORTANCE_KEY if c != "round"]
    pooled = (df["round"] == ROUND_ALL).to_numpy(dtype=bool)
    headline = set(df.loc[pooled, base].astype(str).itertuples(index=False, name=None))
    orphans = [key for key in df.loc[~pooled, base].astype(str).itertuples(index=False, name=None)
               if key not in headline]
    if orphans:
        raise schema.SchemaError(f"{table}: {len(orphans)} round row(s) without their pooled row (round "
                                 f"{ROUND_ALL!r}): every key holding a round's row holds its {ROUND_ALL!r} row")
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
    occluded = df.loc[df["method"] == "occlusion"]
    if len(occluded) and ((occluded["kind"] != "group").any() or (occluded["statistic"] != "mean_abs").any()
                          or (~occluded["scale"].isin(_OCCLUSION_SCALES)).any()):
        raise schema.SchemaError(f"{table}: occlusion's rows are one per channel (kind 'group'), statistic "
                                 f"'mean_abs', scale one of {list(_OCCLUSION_SCALES)}")
    if ((df["n_people"] < 0) | (df["n_units"] < df["n_people"])).any():
        raise schema.SchemaError(f"{table}: n_people is at least 0 and n_units at least n_people")


def assert_piece_importance(df: pd.DataFrame) -> None:
    """One piece's own importance rows, kept while its explanation runs (``models.io.runs.write_explain_piece``): the
    table's columns and dtypes, no null key, each key once and one round only.

    Not :func:`assert_importance`, which a piece's rows cannot pass alone: their pooled rows are written once
    every piece is read. The whole table passes that gate before it is written.

    Raises
    ------
    models.schema.SchemaError
        Columns or dtypes off the contract; a null where a value belongs; a row twice; rows of several rounds.
    """
    table = "a piece's importance"
    schema._assert_frame(df, IMPORTANCE_COLUMNS, IMPORTANCE_DTYPES, table)
    _no_nulls(df, [c for c in IMPORTANCE_COLUMNS if c not in ("ci_low", "ci_high")], table)
    schema._assert_unique(df, IMPORTANCE_KEY, table)
    if df["round"].nunique() > 1:
        raise schema.SchemaError(f"{table}: one piece's rows are of one round, got {sorted(set(df['round']))}")


def assert_attributions(df: pd.DataFrame) -> None:
    """``attributions.parquet``'s gate (module docstring).

    Raises
    ------
    models.schema.SchemaError
        Columns or dtypes off the contract; an effect method's row; an axis
        another method writes; a window, position or count present or absent
        against its axis; a value not finite where something was observed, or
        not NaN where nothing was; identifiers that are not path-safe; a row
        twice.
    """
    table = "attributions"
    schema._assert_frame(df, ATTRIBUTION_COLUMNS, ATTRIBUTION_DTYPES, table)
    _no_nulls(df, ["method", "participant_id", "output", "input", "axis"], table)
    schema._assert_unique(df, ATTRIBUTION_KEY, table)
    schema._assert_ids(df, table)
    _vocabulary(df, "method", METHODS, table)
    _effect_only(df, table)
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


def assert_effects(df: pd.DataFrame) -> None:
    """``effects.parquet``'s gate (module docstring).

    Raises
    ------
    models.schema.SchemaError
        Columns or dtypes off the contract; a null where a value belongs; a
        word outside its vocabulary (``output`` :data:`ALL_OUTPUTS` among
        them); a round that is neither ``"all"`` nor an outer part; ``x`` or
        ``value`` not finite; a curve whose grid points are not 0, 1, ... with
        ``x`` strictly increasing; curves of one input on different grids; an
        ALE row carrying a unit, or an ICE row carrying none; an (input,
        output) without its pooled ALE curve; an ALE bin past position 0
        without a unit or a finite spread, or a spread or count where a row
        has none; identifiers that are not path-safe; a row twice.
    """
    table = "effects"
    schema._assert_frame(df, EFFECT_COLUMNS, EFFECT_DTYPES, table)
    _no_nulls(df, ["method", "round", "input", "output", "position", "x", "value", "scale"], table)
    schema._assert_unique(df, EFFECT_KEY, table)
    _vocabulary(df, "method", EFFECT_METHODS, table)
    _vocabulary(df, "scale", EFFECT_SCALES, table)
    _rounds(df, table)
    if df.empty:
        return
    if (df["output"] == ALL_OUTPUTS).any():
        raise schema.SchemaError(f"{table}: an effect is of one output, never {ALL_OUTPUTS!r}")
    for column in ("x", "value"):
        if not np.isfinite(df[column].to_numpy(dtype="float64")).all():
            raise schema.SchemaError(f"{table}: {column} is not finite on every row")
    ale = (df["method"] == "ale").to_numpy(dtype=bool)
    unit = df[_UNIT].notna().to_numpy()
    if unit[ale].any():
        raise schema.SchemaError(f"{table}: an ALE row is a curve over everyone, and carries no unit")
    if (~unit[~ale]).any():
        raise schema.SchemaError(f"{table}: an ICE row is one unit's line, and carries its participant and window")
    ice = df.loc[~ale]
    schema._assert_ids(ice, table)
    if (ice["window_end"] <= ice["window_start"]).any():
        raise schema.SchemaError(f"{table}: a window ends at or before it starts")
    if (df["position"] < 0).any():
        raise schema.SchemaError(f"{table}: a grid point's position counts from 0")
    ordered = df.sort_values(_CURVE + ["position"], kind="stable", na_position="first")
    curves = ordered.groupby(_CURVE, sort=False, dropna=False)
    expected = curves.cumcount().to_numpy(dtype="int64")
    if (ordered["position"].to_numpy(dtype="int64") != expected).any():
        raise schema.SchemaError(f"{table}: a curve's grid points are 0, 1, ... with none missing")
    steps = curves["x"].diff().to_numpy(dtype="float64")
    if (steps[~np.isnan(steps)] <= 0).any():
        raise schema.SchemaError(f"{table}: x is strictly increasing with position within a curve")
    grids = df.groupby(["input", "position"], sort=False)["x"].nunique()
    sizes = curves.size().groupby(level="input").nunique()
    if (grids > 1).any() or (sizes > 1).any():
        raise schema.SchemaError(f"{table}: every curve of an input is drawn on the input's one grid")
    pooled = df.loc[ale & (df["round"] == ROUND_ALL).to_numpy(dtype=bool), ["input", "output"]]
    held = set(pooled.astype(str).itertuples(index=False, name=None))
    lacking = sorted({key for key in df[["input", "output"]].astype(str).itertuples(index=False, name=None)
                      if key not in held})
    if lacking:
        raise schema.SchemaError(f"{table}: {len(lacking)} (input, output) pair(s) hold effects without their pooled "
                                 f"ALE curve (round {ROUND_ALL!r})")
    first = (df["position"] == 0).to_numpy(dtype=bool)
    spread, counted = df["spread"].to_numpy(dtype="float64"), df["n_units"].notna().to_numpy()
    binned = ale & ~first
    if (~np.isnan(spread[~binned])).any() or counted[~binned].any():
        raise schema.SchemaError(f"{table}: spread and n_units describe an ALE bin: NaN and null at position 0 and "
                                 "on every ICE row")
    if (~np.isfinite(spread[binned])).any() or (~counted[binned]).any() or \
            (df.loc[binned, "n_units"] < 1).any():
        raise schema.SchemaError(f"{table}: from position 1, an ALE row's bin holds at least one unit (n_units) "
                                 "and a finite spread")


# --- the manifest's fields a reader relies on ------------------------------------------------------

#: The fields of an explanation's ``manifest.json`` that a reader relies on (module docstring), gated by
#: :func:`assert_manifest`.
MANIFEST_FIELDS: tuple[str, ...] = ("contract", "explanandum", "control", "reproduced", "pieces", "sample", "checks",
                                    "effects")
#: Each piece's fields in the manifest.
_PIECE_FIELDS: tuple[str, ...] = ("round", "part", "n_units", "n_people", "reproduction_max_error",
                                  "model_fitted_again", "weights_sha256")
#: The checks the manifest holds as their largest over rounds, and under ``rounds`` per round when pooled.
_ROUND_CHECKS: tuple[str, ...] = ("additivity_max_error", "completeness_max_delta", "reproduction_max_error")
#: The manifest's ``checks``: the largest of each round check, permutation's baseline, SHAP's expected values.
_CHECK_FIELDS: tuple[str, ...] = (*_ROUND_CHECKS, "permutation_baseline", "shap_expected")
#: A finished manifest's ``status``: only then are its ``checks`` written. A run still running, or stopped or failed
#: part-way (and resumed by the same command), holds none yet.
_COMPLETE: str = "complete"


def _is_int(value: t.Any) -> bool:
    return isinstance(value, numbers.Integral) and not isinstance(value, bool)


def _is_number(value: t.Any) -> bool:
    return isinstance(value, numbers.Real) and not isinstance(value, bool) and bool(np.isfinite(float(value)))


def _refuse(field: str, says: str) -> t.NoReturn:
    raise schema.SchemaError(f"an explanation's manifest: {field} {says}")


def _mapping(value: t.Any, field: str) -> t.Mapping[str, t.Any]:
    if not isinstance(value, t.Mapping):
        _refuse(field, f"is a mapping, got {type(value).__name__}")
    return value


def _count(value: t.Any, field: str) -> int:
    if not _is_int(value) or value < 0:
        _refuse(field, f"is a whole number from 0, got {value!r}")
    return int(value)


def _optional_number(value: t.Any, field: str) -> None:
    if value is not None and not _is_number(value):
        _refuse(field, f"is a finite number or null, got {value!r}")


def _pieces(manifest: t.Mapping[str, t.Any]) -> list[str]:
    """The pieces' rounds as the tables and ``sample`` key them (:func:`round_label`), after checking each piece."""
    pieces = manifest["pieces"]
    if not isinstance(pieces, list) or not pieces:
        _refuse("pieces", f"is a list of at least one piece, got {pieces!r}")
    parts = []
    for i, piece in enumerate(pieces):
        piece = _mapping(piece, f"pieces[{i}]")
        missing = [f for f in _PIECE_FIELDS if f not in piece]
        if missing:
            _refuse(f"pieces[{i}]", f"lacks {missing}; a piece holds {list(_PIECE_FIELDS)}")
        if not isinstance(piece["round"], str) or not piece["round"]:
            _refuse(f"pieces[{i}].round", f"names the round read, got {piece['round']!r}")
        if piece["part"] is not None and (not _is_int(piece["part"]) or piece["part"] < 0):
            _refuse(f"pieces[{i}].part", f"is an outer part (0, 1, ...) or null, got {piece['part']!r}")
        n_units, n_people = _count(piece["n_units"], f"pieces[{i}].n_units"), \
            _count(piece["n_people"], f"pieces[{i}].n_people")
        if n_units < n_people:
            _refuse(f"pieces[{i}]", f"holds at least as many units as people, got {n_units} and {n_people}")
        _optional_number(piece["reproduction_max_error"], f"pieces[{i}].reproduction_max_error")
        if not isinstance(piece["model_fitted_again"], bool):
            _refuse(f"pieces[{i}].model_fitted_again", f"is true or false, got {piece['model_fitted_again']!r}")
        if piece["weights_sha256"] is not None:
            _mapping(piece["weights_sha256"], f"pieces[{i}].weights_sha256")
        parts.append(piece["part"])
    if any(p is None for p in parts):
        if len(parts) != 1:
            _refuse("pieces", f"name an outer part each when there are several, got parts {parts}")
        return [ROUND_ALL]
    if len(set(parts)) != len(parts):
        _refuse("pieces", f"name each outer part once, got parts {parts}")
    return [round_label(p) for p in parts]


def _keyed_by(value: t.Mapping[str, t.Any], labels: list[str], field: str) -> None:
    if set(value) != set(labels):
        _refuse(field, f"is keyed by the pieces' rounds {labels}, got {sorted(value)}")


def _effects(effects: t.Any) -> None:
    if effects is None:
        return
    effects = _mapping(effects, "effects")
    if set(effects) != {"inputs_rule", "inputs"}:
        _refuse("effects", f"holds exactly 'inputs_rule' and 'inputs', got {sorted(effects)}")
    rule = _mapping(effects["inputs_rule"], "effects.inputs_rule")
    named = rule.get("named")
    if set(rule) == {"named"}:
        if not isinstance(named, list) or not named or not all(isinstance(c, str) and c for c in named):
            _refuse("effects.inputs_rule.named", f"is a list of at least one input, got {named!r}")
    elif set(rule) != {"by", "n", "per_group"} or not isinstance(rule["by"], str) or \
            not _is_int(rule["n"]) or not _is_int(rule["per_group"]):
        _refuse("effects.inputs_rule", f"is {{'named': [...]}} or {{'by', 'n', 'per_group'}}, got {dict(rule)!r}")
    for name, body in _mapping(effects["inputs"], "effects.inputs").items():
        body = _mapping(body, f"effects.inputs[{name!r}]")
        if set(body) != {"n_units_missing", "rounds_without_curve"}:
            _refuse(f"effects.inputs[{name!r}]", f"holds exactly 'n_units_missing' and 'rounds_without_curve', got "
                                                 f"{sorted(body)}")
        _count(body["n_units_missing"], f"effects.inputs[{name!r}].n_units_missing")
        rounds = body["rounds_without_curve"]
        if not isinstance(rounds, list) or not all(_is_int(r) and r >= 0 for r in rounds):
            _refuse(f"effects.inputs[{name!r}].rounds_without_curve", f"is a list of outer parts, got {rounds!r}")


def _checks(manifest: t.Mapping[str, t.Any], labels: list[str]) -> None:
    if "checks" not in manifest and manifest.get("status") != _COMPLETE:
        return  # written when the run finishes
    checks = _mapping(manifest.get("checks"), "checks")
    missing = [f for f in _CHECK_FIELDS if f not in checks]
    if missing:
        _refuse("checks", f"lacks {missing}; it holds {list(_CHECK_FIELDS)}, and 'rounds' when pooled")
    for name in (*_ROUND_CHECKS, "permutation_baseline"):
        _optional_number(checks[name], f"checks.{name}")
    if checks["shap_expected"] is not None:
        _keyed_by(_mapping(checks["shap_expected"], "checks.shap_expected"), labels, "checks.shap_expected")
    pooled = labels != [ROUND_ALL]
    if not pooled:
        if "rounds" in checks:
            _refuse("checks.rounds", "is written for a reading pooled over rounds only")
        return
    rounds = _mapping(checks.get("rounds"), "checks.rounds")
    _keyed_by(rounds, labels, "checks.rounds")
    for label, body in rounds.items():
        body = _mapping(body, f"checks.rounds[{label!r}]")
        lacking = [f for f in _ROUND_CHECKS if f not in body]
        if lacking:
            _refuse(f"checks.rounds[{label!r}]", f"lacks {lacking}")
        for name in _ROUND_CHECKS:
            _optional_number(body[name], f"checks.rounds[{label!r}].{name}")


def assert_manifest(manifest: t.Mapping[str, t.Any]) -> None:
    """An explanation's manifest where a reader enters: its reader-facing fields (module docstring), as the present
    version writes them. A run written under another contract is the reader's to set aside first, by its
    ``contract``; this gate refuses one that reaches it.

    Raises
    ------
    models.schema.SchemaError
        A field of :data:`MANIFEST_FIELDS` missing (``checks`` may wait until the run is ``complete``); a contract
        other than ``models.explain.explanations.CONTRACT``; an explanandum outside ``models.explain.explanations.EXPLANANDA``; a
        control that is not a name or null; ``reproduced`` not ``true``, ``false`` or null; no piece, a piece off
        its fields, several pieces not each naming its own outer part; ``sample`` or ``checks`` not keyed by the
        pieces' rounds; ``checks.rounds`` on a single piece, or missing on a pooled one; ``effects`` off its shape.
    """
    from riseup.models.explain import explanations

    manifest = _mapping(manifest, "the manifest")
    missing = [f for f in MANIFEST_FIELDS if f not in manifest and not (f == "checks"
                                                                         and manifest.get("status") != _COMPLETE)]
    if missing:
        _refuse("the manifest", f"lacks {missing}: a reader relies on {list(MANIFEST_FIELDS)}")
    contract = manifest["contract"]
    if not _is_int(contract) or contract != explanations.CONTRACT:
        _refuse("contract", f"is {contract!r}, and this version reads contract {explanations.CONTRACT}")
    if manifest["explanandum"] not in explanations.EXPLANANDA:
        _refuse("explanandum", f"is one of {list(explanations.EXPLANANDA)}, got {manifest['explanandum']!r}")
    control = manifest["control"]
    if control is not None and (not isinstance(control, str) or not control):
        _refuse("control", f"names the permutation control explained, or is null, got {control!r}")
    if manifest["reproduced"] is not None and not isinstance(manifest["reproduced"], bool):
        _refuse("reproduced", f"is true, false or null, got {manifest['reproduced']!r}")
    labels = _pieces(manifest)
    sample = _mapping(manifest["sample"], "sample")
    if set(sample) != {"max_people", "n_people"}:
        _refuse("sample", f"holds exactly 'max_people' and 'n_people', got {sorted(sample)}")
    if not _is_int(sample["max_people"]) or sample["max_people"] < 1:
        _refuse("sample.max_people", f"is a whole number from 1, got {sample['max_people']!r}")
    sampled = _mapping(sample["n_people"], "sample.n_people")
    _keyed_by(sampled, labels, "sample.n_people")
    for label, n in sampled.items():
        _count(n, f"sample.n_people[{label!r}]")
    _checks(manifest, labels)
    _effects(manifest["effects"])
