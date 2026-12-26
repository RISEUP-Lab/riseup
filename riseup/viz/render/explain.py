"""Figures of an explanation run: what a kept model relies on, drawn from its two tables.

Every renderer takes the explanation's frames
(``importance.parquet`` and ``attributions.parquet``, as
``riseup.models.io.runs`` reads them; their columns are documented in
``riseup/models/explain/tables.py``) and returns a
:class:`matplotlib.figure.Figure`; it imports neither ``models`` nor
``analysis`` and opens no file. ``riseup.run.explain`` saves them through
:func:`riseup.viz.figures.save_figure`, under ``figures/explain/<run id>/``.

The figures:

- :func:`importance_bars` -- global importance, one horizontal bar per input
  or group, sorted, the top *N* drawn and the rest counted; permutation
  importance with its people-resampling interval as a whisker;
- :func:`beeswarm` -- local attributions, one dot per unit per input, coloured
  by the input's value on a violet ramp (the SHAP "summary" plot), for the top
  *N* inputs;
- :func:`person_heatmap` -- people by top inputs, each cell a person's mean
  local attribution, the people in :func:`heatmap_people`'s order and the
  inputs named above and below the grid;
- :func:`hour_channel_heatmap`, :func:`day_channel_heatmap` and
  :func:`person_map` -- integrated gradients: the mean attribution per hour of
  the day and channel, per day of the window and channel, and one person's
  day-by-hour map for one channel; :func:`channel_heatmap` draws either map for
  integrated gradients or occlusion, naming what each takes a block away to,
  on a colour scale that two maps share when given one limit
  (:func:`channel_limit`);
- :func:`importance_rounds` -- one importance chart with each round's value as
  a dot beside the pooled one, each bar coloured by the evidence it is relied on
  (``viz.views.explain.evidence``: full, a lighter hatched shade, or grey; a bar
  with no interval in a colour of its own that claims nothing), the interval
  over people as a whisker and, where shown, the interval across the parts as a
  thin dashed line above the bar, and the permutation control's reading (one
  draw of chance) on the same axis;
- :func:`ale_curves` -- feature effects: each input's pooled ALE curve in bold,
  each round's thin, the spread of the local effects as a band, the input's
  deciles marked on its axis (its curve's points, where they are whole numbers
  one apart), every panel on one vertical scale;
  :func:`ice_panel` -- centred ICE lines with the pooled ALE curve over them;
  :func:`shap_dependence` -- an input's value against its SHAP push, coloured
  and marked by round, the legend beside the chart.

**The words on a figure are a reader's**: a window (never a "unit"), a push
(never an "attribution"), "all rounds together" (never "pooled"), and a
direction, "towards <output>", wherever the output is a category
(:func:`_towards`).

**An explanation pooled over rounds** holds a pooled row (``round`` ``"all"``)
and one row per round; :func:`explanation_figures`, which the explain runner
saves, draws the pooled rows only, and the Explain tab draws the rounds beside
them (``riseup.viz.views.explain`` decides what).

Three rules, beside :mod:`riseup.viz.render.mpl`'s (no ``pyplot``, no file
access, colours from :mod:`riseup.viz.palette`):

- **A signed attribution's colour scale is diverging and centred on zero**
  (``palette.DIVERGING``, ``TwoSlopeNorm``): blue pushes the prediction down,
  red pushes it up, the grey midpoint is no push.
- **A cell with nothing observed is blank**, never coloured as a zero: a masked
  slot gets no attribution (``attributions.parquet``'s NaN), and the figure
  says so in its legend.
- **The in-sample mark is on the figure**, in the warning colour, whenever the
  people explained were fitted (``mark``, the run's own words), as well as in
  the sidecar.
"""

from __future__ import annotations

import typing as t

import numpy as np
import pandas as pd
from matplotlib import rc_context
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.figure import Figure
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from riseup.viz import palette
from riseup.viz.render.mpl import _rc
from riseup.viz.views import explain as explain_view
from riseup.viz.words import plural



def _count(n: int, word: str, many: str | None = None) -> str:
    """``n`` with its word, thousands separated, the word singular for one: "1 window", "9,154 windows"."""
    return plural(n, word, many).replace(str(n), f"{n:,}", 1)

__all__ = [
    "ATTRIBUTION_COLUMNS_READ",
    "STATE_COLOURS",
    "STATE_HATCHES",
    "TOP_N",
    "ale_curves",
    "beeswarm",
    "channel_heatmap",
    "channel_limit",
    "day_channel_heatmap",
    "draw_figure",
    "explanation_figures",
    "figure_choices",
    "figure_words",
    "heatmap_people",
    "hour_channel_heatmap",
    "ice_panel",
    "importance_bars",
    "importance_rounds",
    "map_people",
    "person_heatmap",
    "person_map",
    "pooled",
    "shap_dependence",
]

#: How many inputs a figure draws before counting the rest: a display choice.
TOP_N: int = 20
#: How many people a heatmap draws before counting the rest.
MAX_PEOPLE: int = 40
#: The columns of the attributions table (``models.explain.tables.ATTRIBUTION_COLUMNS``) each function drawing local
#: attributions reads, by its name: handed a frame of these columns alone, each draws what the whole table draws, so
#: a caller reads no more of the file (the Explain tab). ``channel_limit`` reads :func:`channel_heatmap`'s grid,
#: :func:`heatmap_people` :func:`person_heatmap`'s.
ATTRIBUTION_COLUMNS_READ: dict[str, tuple[str, ...]] = {
    "beeswarm": ("method", "axis", "output", "input", "value", "input_value", "participant_id", "window_start",
                 "window_end"),
    "channel_heatmap": ("method", "axis", "output", "input", "position", "value"),
    "channel_limit": ("method", "axis", "output", "input", "position", "value"),
    "heatmap_people": ("method", "axis", "output", "input", "participant_id", "value"),
    "person_heatmap": ("method", "axis", "output", "input", "participant_id", "value"),
    "person_map": ("method", "axis", "output", "participant_id", "input", "position", "value"),
    "shap_dependence": ("method", "axis", "output", "input", "participant_id", "value", "input_value"),
}

#: Each statistic in words, as :func:`figure_words` names a figure on another page (kept as it is there).
_STATISTIC_WORDS: dict[str, str] = {
    "loss_of_score": "score lost when shuffled",
    "mean_abs": "mean |attribution|",
    "coefficient": "coefficient on the standardised input",
}
#: The words beside each statistic's axis on a figure: a reader's words (a push, never an "attribution").
_AXIS_WORDS: dict[str, str] = {
    "loss_of_score": "score lost when shuffled",
    "mean_abs": "mean size of the push",
    "coefficient": "coefficient on the standardised input",
}
_SCALE_WORDS: dict[str, str] = {"log_odds": "log-odds", "probability": "probability",
                                "target_units": "the label's units", "standardised_input": "per SD"}
_METHOD_WORDS: dict[str, str] = {"permutation": "Permutation importance", "shap": "SHAP",
                                 "linear": "Linear terms", "integrated_gradients": "Integrated gradients",
                                 "occlusion": "Occlusion", "ale": "Input effects (ALE)", "ice": "ICE"}
#: What each map's method takes away (its subtitle), by the map's axis: a position of the map is an hour of the day
#: or a day of the window.
_REMOVAL_WORDS: dict[str, str] = {"integrated_gradients": "pushes measured from the training mean",
                                  "occlusion": "each {position} of a channel marked missing in turn"}
#: The pooled row's round (``models.explain.tables.ROUND_ALL``).
_POOLED: str = "all"

#: The outputs a figure names no direction for: one number over every output (``models.explain.tables.ALL_OUTPUTS``)
#: and a value task's single output (``models.schema.REGRESSION_OUTPUT``), where a push moves the prediction itself.
#: Spelled out here, since this module imports nothing from ``models``; a test holds them to those constants.
_NO_DIRECTION: frozenset[str] = frozenset({"*", "prediction"})


def _towards(output: t.Any) -> str:
    """The direction a push is towards, as a figure says it: ``"towards case"`` for a category's output; ``""``
    where the output is no category (:data:`_NO_DIRECTION`)."""
    return "" if output is None or str(output) in _NO_DIRECTION else f"towards {output}"


def _parts(*parts: str) -> str:
    """A subtitle from its parts, the empty ones left out, joined by a centred dot."""
    return " · ".join(part for part in parts if part)


def pooled(frame: pd.DataFrame) -> pd.DataFrame:
    """The pooled rows of an importance or effects table (``round`` ``"all"``): every row of one that records no
    round."""
    if "round" not in frame.columns:
        return frame
    return frame.loc[(frame["round"] == _POOLED).to_numpy(dtype=bool)]


def _diverging() -> LinearSegmentedColormap:
    return LinearSegmentedColormap.from_list("riseup_diverging", list(palette.DIVERGING)).with_extremes(
        bad=palette.GROUND)


def _largest(values: np.ndarray) -> float:
    """The largest absolute finite value; 0.0 where there is none."""
    finite = np.asarray(values, dtype="float64")
    finite = finite[np.isfinite(finite)]
    return float(np.abs(finite).max()) if finite.size else 0.0


def _norm(values: np.ndarray, limit: float | None = None) -> TwoSlopeNorm:
    """Centred on zero, symmetric: equal pushes either way get equal colours. With ``limit`` the scale runs to
    ±``limit`` (at least the values' own largest, so nothing is clipped): two figures given one limit share a scale."""
    bound = _largest(values)
    if limit is not None and np.isfinite(limit):
        bound = max(bound, float(limit))
    bound = bound if bound > 0 else 1.0
    return TwoSlopeNorm(vcenter=0.0, vmin=-bound, vmax=bound)


def _title(fig: Figure, ax, title: str, subtitle: str, mark: str | None) -> None:
    """The figure's title, the subtitle saying what is drawn over whom, and the in-sample mark when there is one, on
    its own line under the chart: each placed by the layout, so nothing overlaps."""
    fig.suptitle(title, x=0.01, ha="left", fontsize=12, fontweight="bold")
    ax.set_title(subtitle, loc="left", fontsize=8.5, color=palette.INK_SECONDARY)
    if mark:
        fig.supxlabel(mark, x=0.01, ha="left", fontsize=9, color=palette.STATUS["critical"], fontweight="bold")


def _rest(ax, n_rest: int, what: str) -> None:
    if n_rest > 0:
        ax.text(0.0, -0.08, f"and {n_rest} more {what}, not drawn", transform=ax.transAxes, ha="left",
                va="top", fontsize=8, color=palette.INK_MUTED)


# --- global importance -------------------------------------------------------------------------------


def importance_bars(importance: pd.DataFrame, *, method: str, kind: str, statistic: str, output: str,
                    top_n: int = TOP_N, mark: str | None = None, width: float = 7.0) -> Figure:
    """Global importance: one bar per input or group, largest first, the top ``top_n`` drawn.

    A ``loss_of_score`` bar carries its interval as a whisker (a bar whose whisker's
    lower end is at or below zero is no evidence the model relies on it); a coefficient keeps its
    sign, sorted by size. The subtitle names what the number is and over how many
    people and units.
    """
    rows = importance.loc[(importance["method"] == method) & (importance["kind"] == kind)
                          & (importance["statistic"] == statistic) & (importance["output"] == output)]
    rows = rows.assign(size=rows["value"].abs()).sort_values(["size", "input"], ascending=[False, True])
    shown = rows.head(top_n).iloc[::-1]
    with rc_context(_rc()):
        fig = Figure(figsize=(width, 1.2 + 0.28 * max(len(shown), 1)), layout="constrained")
        ax = fig.subplots()
        y = np.arange(len(shown))
        ax.barh(y, shown["value"].to_numpy(dtype="float64"), height=0.6, color=palette.CATEGORICAL[0])
        if statistic == "loss_of_score" and shown["ci_low"].notna().any():
            low = (shown["value"] - shown["ci_low"]).clip(lower=0)
            high = (shown["ci_high"] - shown["value"]).clip(lower=0)
            ax.errorbar(shown["value"].to_numpy(), y, xerr=[low.to_numpy(), high.to_numpy()], fmt="none",
                    ecolor=palette.INK_SECONDARY,
                        elinewidth=1.0, capsize=2)
        ax.axvline(0.0, color=palette.AXIS, linewidth=1.0)
        ax.set_yticks(y, shown["input"].astype(str).tolist(), fontsize=8)
        ax.xaxis.grid(True)
        ax.set_axisbelow(True)
        scale = str(rows["scale"].iloc[0]) if len(rows) else ""
        ax.set_xlabel(f"{_AXIS_WORDS.get(statistic, statistic)} ({_SCALE_WORDS.get(scale, scale)})")
        if not len(shown):
            ax.text(0.5, 0.5, "nothing to draw: the model reads no input here", transform=ax.transAxes,
                    ha="center", va="center", fontsize=9, color=palette.INK_MUTED)
        _rest(ax, len(rows) - len(shown), "inputs" if kind == "input" else "sets of inputs")
        people = int(rows["n_people"].iloc[0]) if len(rows) else 0
        units = int(rows["n_units"].iloc[0]) if len(rows) else 0
        what = "inputs" if kind == "input" else "sets of inputs"
        _title(fig, ax, f"{_METHOD_WORDS.get(method, method)}: {what}",
               _parts(_towards(output), _count(people, "person", "people"), _count(units, "window"),
                      "whiskers: 95 % interval over people" if statistic == "loss_of_score" else ""), mark)
    return fig


# --- local attributions of a table model -------------------------------------------------------------


def _top_inputs(local: pd.DataFrame, top_n: int) -> tuple[list[str], int]:
    order = local.groupby("input")["value"].apply(lambda v: float(np.abs(v).mean())).sort_values(ascending=False)
    return [str(i) for i in order.index[:top_n]], max(len(order) - top_n, 0)


#: The beeswarm's ramp for an input's value, low to high: the palette's violets (its sleep-stage ramp around the
#: categorical violet). Not blue, which on the Explain tab means "relied on" (and a push down on its maps), nor red, a
#: push up; its lightest step still clears 3:1 on the figures' white ground.
_VALUE_RAMP: tuple[str, ...] = (palette.SLEEP_STAGE["awake_in_spt"].colour, palette.CATEGORICAL[6],
                                palette.SLEEP_STAGE["asleep"].colour)


def beeswarm(attributions: pd.DataFrame, *, method: str, output: str, scale: str | None = None,
             top_n: int = TOP_N, mark: str | None = None, width: float = 7.5) -> Figure:
    """Local attributions: one dot per unit per input, the inputs ranked by mean |attribution|, each dot coloured
    by the unit's value of the input on :data:`_VALUE_RAMP` (light low, dark high; grey where it was missing).

    ``scale`` is the space the attributions are in (the importance table's ``scale`` of the method's
    ``mean_abs`` rows), named on the axis."""
    local = attributions.loc[(attributions["method"] == method) & (attributions["axis"] == "input")
                             & (attributions["output"] == output)]
    names, n_rest = _top_inputs(local, top_n)
    cmap = LinearSegmentedColormap.from_list("riseup_value", list(_VALUE_RAMP))
    rng = np.random.default_rng(0)  # a fixed jitter: a figure drawn twice is the same figure
    with rc_context(_rc()):
        fig = Figure(figsize=(width, 1.3 + 0.32 * max(len(names), 1)), layout="constrained")
        ax = fig.subplots()
        for row, name in enumerate(reversed(names)):
            mine = local.loc[local["input"] == name]
            values = mine["value"].to_numpy(dtype="float64")
            shown = mine["input_value"].to_numpy(dtype="float64")
            rank = pd.Series(shown).rank(pct=True).to_numpy()
            jitter = rng.uniform(-0.3, 0.3, size=len(values))
            missing = ~np.isfinite(shown)
            ax.scatter(values[missing], row + jitter[missing], s=6, color=palette.INK_MUTED, linewidths=0)
            ax.scatter(values[~missing], row + jitter[~missing], s=6, c=rank[~missing], cmap=cmap, vmin=0, vmax=1,
                       linewidths=0)
        ax.axvline(0.0, color=palette.AXIS, linewidth=1.0)
        ax.set_yticks(np.arange(len(names)), list(reversed(names)), fontsize=8)
        ax.set_xlabel(f"push {_towards(output) or 'on the prediction'}"
                      + (f" ({_SCALE_WORDS.get(scale, scale)})" if scale else ""))
        ax.xaxis.grid(True)
        ax.set_axisbelow(True)
        _rest(ax, n_rest, "inputs")
        mappable = ax.collections[-1] if ax.collections else None
        if mappable is not None:
            bar = fig.colorbar(mappable, ax=ax, pad=0.01, aspect=30)
            bar.set_ticks([0, 1], labels=["low", "high"])
            bar.set_label("the input's value, ranked", fontsize=8)
        if (~np.isfinite(local["input_value"].to_numpy(dtype="float64"))).any():
            fig.legend(handles=[Patch(facecolor=palette.INK_MUTED, label="input missing")],
                       loc="outside lower right", frameon=False, fontsize=8)
        n_units = len(local[["participant_id", "window_start", "window_end"]].drop_duplicates())
        _title(fig, ax, f"{_METHOD_WORDS.get(method, method)}: each window's pushes",
               _parts(_towards(output), _count(n_units, "window"), "one dot per window and input"), mark)
    return fig


def _person_grid(attributions: pd.DataFrame, *, method: str, output: str,
                 top_n: int) -> tuple[pd.DataFrame, list[str], int]:
    """People by the top inputs, each cell a person's mean local attribution, the strongest person first (the
    largest sum of absolute cells); the inputs drawn and how many more there are."""
    local = attributions.loc[(attributions["method"] == method) & (attributions["axis"] == "input")
                             & (attributions["output"] == output)]
    names, n_rest = _top_inputs(local, top_n)
    grid = (local.loc[local["input"].isin(names)].groupby(["participant_id", "input"])["value"].mean()
            .unstack("input").reindex(columns=names))
    strength = grid.abs().sum(axis=1).sort_values(ascending=False, kind="stable")
    return grid.loc[strength.index], names, n_rest


def heatmap_people(attributions: pd.DataFrame, *, method: str, output: str, top_n: int = TOP_N,
                   max_people: int = MAX_PEOPLE) -> list[str]:
    """The people :func:`person_heatmap` draws, in its row order, strongest first: the ``max_people`` with the
    largest sum of absolute mean attributions over the top ``top_n`` inputs."""
    grid, _, _ = _person_grid(attributions, method=method, output=output, top_n=top_n)
    return [str(p) for p in grid.index[:max_people]]


def person_heatmap(attributions: pd.DataFrame, *, method: str, output: str, top_n: int = TOP_N,
                   max_people: int = MAX_PEOPLE, scale: str | None = None, mark: str | None = None,
                   width: float = 8.0) -> Figure:
    """People by the top inputs: each cell a person's mean local attribution, diverging and centred on zero.

    The people drawn are :func:`heatmap_people`'s, in its order; the rest are counted. The inputs are named above
    the grid and below it, and the colour bar says what a cell is, in ``scale``'s words where given (the space the
    method's attributions are in, as :func:`beeswarm` takes it).
    """
    full, names, n_rest = _person_grid(attributions, method=method, output=output, top_n=top_n)
    people = heatmap_people(attributions, method=method, output=output, top_n=top_n, max_people=max_people)
    grid = full.loc[[p for p in full.index if str(p) in set(people)]]
    with rc_context(_rc()):
        fig = Figure(figsize=(width, 1.6 + 0.2 * max(len(people), 1)), layout="constrained")
        ax = fig.subplots()
        image = ax.imshow(np.ma.masked_invalid(grid.to_numpy(dtype="float64")), aspect="auto", cmap=_diverging(),
                          norm=_norm(grid.to_numpy()), interpolation="nearest")
        ax.set_xticks(np.arange(len(names)), names, rotation=60, ha="right", fontsize=7)
        # The inputs named on top as well, so a long grid is read without scrolling to its foot.
        ax.tick_params(axis="x", top=True, labeltop=True)
        for tick in ax.xaxis.get_major_ticks():
            tick.label2.set_rotation(60)
            tick.label2.set_horizontalalignment("left")
            tick.label2.set_rotation_mode("anchor")
        ax.set_yticks(np.arange(len(people)), people, fontsize=7)
        bar = fig.colorbar(image, ax=ax, pad=0.01, aspect=30)
        bar.set_label(f"mean push{f' ({_SCALE_WORDS.get(scale, scale)})' if scale else ''}: blue down, red up",
                      fontsize=8)
        _title(fig, ax, f"{_METHOD_WORDS.get(method, method)}: per person",
               _parts(_towards(output), f"{len(people)} of {len(full)} people",
                      f"the top {len(names)} inputs" + (f" of {len(names) + n_rest}" if n_rest else "")), mark)
    return fig


# --- integrated gradients ------------------------------------------------------------------------


def _axis_grid(attributions: pd.DataFrame, axis: str, output: str,
               method: str = "integrated_gradients") -> pd.DataFrame:
    """Channels by positions: the mean over units of the per-unit sums, over the units that observed the cell."""
    rows = attributions.loc[(attributions["method"] == method) & (attributions["axis"] == axis)
                            & (attributions["output"] == output)]
    return rows.groupby(["input", "position"])["value"].mean().unstack("position")


def channel_limit(attributions: pd.DataFrame, *, method: str, axis: str, output: str) -> float:
    """The largest absolute value of the grid :func:`channel_heatmap` draws for ``method`` on ``axis``: 0.0 where
    there is nothing. The largest of two methods' limits, passed to both as ``limit``, puts them on one scale."""
    return _largest(_axis_grid(attributions, axis, output, method).to_numpy(dtype="float64"))


def _channel_heatmap(attributions: pd.DataFrame, *, axis: str, output: str, xlabel: str, title: str,
                     mark: str | None, width: float, method: str = "integrated_gradients",
                     limit: float | None = None) -> Figure:
    grid = _axis_grid(attributions, axis, output, method)
    with rc_context(_rc()):
        fig = Figure(figsize=(width, 1.8 + 0.45 * max(len(grid), 1)), layout="constrained")
        ax = fig.subplots()
        values = grid.to_numpy(dtype="float64")
        image = ax.imshow(np.ma.masked_invalid(values), aspect="auto", cmap=_diverging(),
                          norm=_norm(values, limit), interpolation="nearest")
        ax.set_yticks(np.arange(len(grid)), [str(c) for c in grid.index], fontsize=9)
        positions = [int(p) for p in grid.columns]
        step = max(1, len(positions) // 12)
        ax.set_xticks(np.arange(len(positions))[::step], [str(p) for p in positions][::step], fontsize=9)
        ax.set_xlabel(xlabel)
        bar = fig.colorbar(image, ax=ax, pad=0.01, aspect=20)
        bar.set_label("push: blue down, red up", fontsize=8)
        fig.legend(handles=[Patch(facecolor=palette.GROUND, edgecolor=palette.AXIS, label="nothing recorded")],
                   loc="outside lower right", frameon=False, fontsize=8)
        position = "hour" if axis == "hour" else "day"
        push = f"average push {_towards(output)}".strip()
        _title(fig, ax, title, _parts(push, _REMOVAL_WORDS.get(method, method).format(position=position)), mark)
    return fig


#: Each axis of :func:`channel_heatmap`: its label and the words of its title.
_MAP_AXES: dict[str, tuple[str, str]] = {"hour": ("hour of the day", "hour of the day by channel"),
                                         "day": ("day of the window (from 0)", "day of the window by channel")}


def channel_heatmap(attributions: pd.DataFrame, *, method: str, axis: str, output: str, mark: str | None = None,
                    width: float = 7.0, limit: float | None = None) -> Figure:
    """A channel-by-position map of ``method`` (``integrated_gradients`` or ``occlusion``) on ``axis`` (``hour`` or
    ``day``): the mean over units of each unit's per-cell value, diverging and centred on zero, a cell nothing
    observed blank; its subtitle names the average push and what the method takes away.

    ``limit`` sets the colour scale to ±``limit`` (at least the grid's own largest |value|): the same limit given to
    two maps (:func:`channel_limit`) puts them on one scale. Drawn for the full width of a page."""
    xlabel, what = _MAP_AXES[axis]
    return _channel_heatmap(attributions, axis=axis, output=output, xlabel=xlabel,
                            title=f"{_METHOD_WORDS.get(method, method)}: {what}", mark=mark, width=width,
                            method=method, limit=limit)


def hour_channel_heatmap(attributions: pd.DataFrame, *, output: str, mark: str | None = None,
                         width: float = 9.0) -> Figure:
    """Integrated gradients by hour of the day and channel (the mean over units of each unit's hourly sums)."""
    return _channel_heatmap(attributions, axis="hour", output=output, xlabel="hour of the day",
                            title="Integrated gradients: hour of the day by channel", mark=mark, width=width)


def day_channel_heatmap(attributions: pd.DataFrame, *, output: str, mark: str | None = None,
                        width: float = 7.0) -> Figure:
    """Integrated gradients by day of the window and channel (the mean over units of each unit's daily sums)."""
    return _channel_heatmap(attributions, axis="day", output=output, xlabel="day of the window (from 0)",
                            title="Integrated gradients: day of the window by channel", mark=mark, width=width)


def person_map(attributions: pd.DataFrame, *, participant_id: str, channel: str, output: str,
               mark: str | None = None, width: float = 9.0) -> Figure:
    """One person's day-by-hour map for one channel: their units' mean attribution at each day of the window and
    hour of the day; a cell none of their units observed is blank."""
    rows = attributions.loc[(attributions["method"] == "integrated_gradients")
                            & (attributions["axis"] == "person_day_hour") & (attributions["output"] == output)
                            & (attributions["participant_id"] == participant_id)
                            & (attributions["input"] == channel)].sort_values("position")
    positions = rows["position"].to_numpy(dtype="int64")
    hours = 24
    days = int(positions.max()) // hours + 1 if len(positions) else 0
    grid = np.full((days, hours), np.nan)
    if len(positions):
        grid.reshape(-1)[positions] = rows["value"].to_numpy(dtype="float64")
    with rc_context(_rc()):
        fig = Figure(figsize=(width, 1.8 + 0.35 * max(days, 1)), layout="constrained")
        ax = fig.subplots()
        image = ax.imshow(np.ma.masked_invalid(grid), aspect="auto", cmap=_diverging(), norm=_norm(grid),
                          interpolation="nearest")
        ax.set_yticks(np.arange(days), [str(d) for d in range(days)], fontsize=8)
        ax.set_ylabel("day of the window")
        ax.set_xticks(np.arange(0, hours, 2), [str(h) for h in range(0, hours, 2)], fontsize=8)
        ax.set_xlabel("hour of the day")
        bar = fig.colorbar(image, ax=ax, pad=0.01, aspect=20)
        bar.set_label("push: blue down, red up", fontsize=8)
        fig.legend(handles=[Patch(facecolor=palette.GROUND, edgecolor=palette.AXIS, label="nothing recorded")],
                   loc="outside lower right", frameon=False, fontsize=8)
        _title(fig, ax, f"Integrated gradients: {participant_id}, {channel}",
               _parts(f"average push {_towards(output)}".strip(), "over this person's windows, at each day and hour"),
               mark)
    return fig


# --- the spread across rounds ----------------------------------------------------------------------------


#: Each evidence state's bar (``viz.views.explain.evidence``): full colour where the model is relied on, a lighter
#: shade of the same colour, hatched so it reads without its hue, where two intervals disagree, grey where there is
#: no evidence. A bar with no interval (a mean absolute attribution's, a coefficient's) claims nothing, so it is
#: drawn in none of those: the categorical orange, the hue the palette keeps apart from its blue under every colour
#: vision (the first three categorical slots stay distinguishable in every pair), plainly not the grey of "no
#: evidence", and above 3:1 on the figures' white ground. It has no legend entry of its own.
STATE_COLOURS: dict[str, str] = {explain_view.RELIED_ON: palette.CATEGORICAL[0],
                                 explain_view.MIXED: palette.SEQUENTIAL[2],
                                 explain_view.NO_EVIDENCE: palette.AXIS,
                                 explain_view.NO_INTERVAL: palette.CATEGORICAL[1]}
STATE_HATCHES: dict[str, str | None] = {explain_view.MIXED: "////"}


#: :func:`importance_rounds`' height, in inches: the title, subtitle and x axis; each line of the legend; each row of
#: inputs; and the least the rows take together, however few they are.
_IMPORTANCE_FRAME_IN: float = 1.25
_LEGEND_ROW_IN: float = 0.17
_ROW_IN: float = 0.4
_MIN_ROWS_IN: float = 0.9


def importance_rounds(pooled_rows: pd.DataFrame, rounds: pd.DataFrame, *, chance: pd.DataFrame | None = None,
                      axis: str, title: str, subtitle: str, n_more: int = 0,
                      evidence_words: t.Mapping[str, str] | None = None, mark: str | None = None,
                      width: float = 7.5) -> Figure:
    """One importance chart, the spread across rounds drawn: each input's pooled value as a bar with its interval
    over people as a whisker, each round's own value as a dot on the same row, and the permutation control's pooled
    value (one draw of what chance gives, scored on its own shuffled labels) as a hollow diamond with its interval,
    just under the bar, on the same axis.

    ``pooled_rows``, ``rounds`` and ``chance`` are ``viz.views.explain.importance_view``'s frames, largest first.
    Where ``pooled_rows`` holds ``across_low`` and ``across_high`` (the interval across the parts; NaN where it is
    not shown), each finite one is drawn as a thin dashed line with small caps just above its bar, so both intervals
    the colour reads can be checked by eye; a frame without the columns draws none. Each bar is coloured by its
    ``evidence`` (``viz.views.explain.evidence``, :data:`STATE_COLOURS`): full colour, a lighter hatched shade where
    two intervals disagree, grey where there is no evidence, the no-interval colour where there is no interval.
    ``evidence_words`` (``viz.views.explain.evidence_words``) names **every** state it holds in the legend, in its
    order, drawn or not, so the legend is the whole rule; the legend then takes two columns (each entry is a
    phrase). Without it, or where no bar has an interval, the bar is named "all rounds (the mean)", in its own
    colour. The whisker is named "interval over people" wherever one is drawn, the dashed line "interval across the
    parts" wherever one is.
    """
    shown = pooled_rows.iloc[::-1].reset_index(drop=True)
    y_of = {name: i for i, name in enumerate(shown["input"].astype(str))}
    with rc_context(_rc()):
        fig = Figure(figsize=(width, 1.5 + 0.32 * max(len(shown), 1)), layout="constrained")
        ax = fig.subplots()
        y = np.arange(len(shown))
        states = (shown["evidence"].astype(str).to_numpy() if "evidence" in shown
                  else np.full(len(shown), explain_view.NO_INTERVAL))
        values = shown["value"].to_numpy(dtype="float64")
        no_interval = STATE_COLOURS[explain_view.NO_INTERVAL]
        for state in dict.fromkeys(states):
            mine = states == state
            hatch = STATE_HATCHES.get(state)
            ax.barh(y[mine], values[mine], height=0.55, color=STATE_COLOURS.get(state, no_interval),
                    hatch=hatch, edgecolor=palette.CATEGORICAL[0] if hatch else "none", linewidth=0)
        low, high = shown["ci_low"].to_numpy(dtype="float64"), shown["ci_high"].to_numpy(dtype="float64")
        has = np.isfinite(low) & np.isfinite(high)
        whisker = None
        if has.any():
            whisker = ax.errorbar(values[has], y[has], xerr=[np.clip(values[has] - low[has], 0, None),
                                                             np.clip(high[has] - values[has], 0, None)],
                                  fmt="none", ecolor=palette.INK_SECONDARY, elinewidth=1.0, capsize=2,
                                  label="interval over people")
        missing = np.full(len(shown), np.nan)
        across_low = shown["across_low"].to_numpy(dtype="float64") if "across_low" in shown else missing
        across_high = shown["across_high"].to_numpy(dtype="float64") if "across_high" in shown else missing
        across = np.isfinite(across_low) & np.isfinite(across_high)
        if across.any():
            # Just above the bar (the control's diamond sits just under it), thinner, lighter and dashed: a second
            # interval, readable even where it is narrower than the whisker.
            ay = y[across] + 0.32
            ax.hlines(ay, across_low[across], across_high[across], color=palette.INK_MUTED, linewidth=0.9,
                      linestyles=(0, (3, 2)), zorder=2.5)
            for end in (across_low[across], across_high[across]):
                ax.scatter(end, ay, marker="|", s=18, color=palette.INK_MUTED, linewidths=0.9, zorder=2.5)
        stated = [state for state in (evidence_words or {})
                  if state in (explain_view.RELIED_ON, explain_view.MIXED, explain_view.NO_EVIDENCE)]
        claims = bool(set(states) & {explain_view.RELIED_ON, explain_view.MIXED, explain_view.NO_EVIDENCE})
        if stated and claims:
            handles = [Patch(facecolor=STATE_COLOURS[state], hatch=STATE_HATCHES.get(state),
                             edgecolor=palette.CATEGORICAL[0] if STATE_HATCHES.get(state) else "none",
                             label=evidence_words[state])
                       for state in stated]
        else:
            colour = STATE_COLOURS.get(str(states[0]), no_interval) if len(states) else no_interval
            handles = [Patch(facecolor=colour, label="all rounds (the mean)")]
        if whisker is not None:
            handles.append(whisker)
        if across.any():
            handles.append(Line2D([], [], color=palette.INK_MUTED, linewidth=0.9, linestyle=(0, (3, 2)),
                                  label="interval across the parts"))
        if len(rounds):
            ry = rounds["input"].astype(str).map(y_of).to_numpy(dtype="float64")
            ax.scatter(rounds["value"].to_numpy(dtype="float64"), ry, s=14, color=palette.INK,
                       zorder=3, linewidths=0, label="each round")
            handles.append(Line2D([], [], marker="o", linestyle="none", markersize=4, color=palette.INK,
                                  label="each round"))
        if chance is not None and len(chance):
            cy = chance["input"].astype(str).map(y_of).to_numpy(dtype="float64") - 0.3
            cv = chance["value"].to_numpy(dtype="float64")
            cl, ch = chance["ci_low"].to_numpy(dtype="float64"), chance["ci_high"].to_numpy(dtype="float64")
            ok = np.isfinite(cl) & np.isfinite(ch)
            if ok.any():
                ax.hlines(cy[ok], cl[ok], ch[ok], color=palette.INK_MUTED, linewidth=1.0)
            ax.scatter(cv, cy, s=22, marker="D", facecolors="none", edgecolors=palette.INK_SECONDARY, zorder=3)
            handles.append(Line2D([], [], marker="D", linestyle="none", markersize=5, markerfacecolor="none",
                                  markeredgecolor=palette.INK_SECONDARY,
                                  label="the permutation control, with its whisker (one draw of chance)"))
        ax.axvline(0.0, color=palette.INK_MUTED, linewidth=1.0)
        ax.set_yticks(y, shown["input"].astype(str).tolist(), fontsize=8)
        ax.xaxis.grid(True)
        ax.set_axisbelow(True)
        ax.set_xlabel(axis)
        if not len(shown):
            ax.text(0.5, 0.5, "nothing to draw", transform=ax.transAxes, ha="center", va="center", fontsize=9,
                    color=palette.INK_MUTED)
        _rest(ax, n_more, "inputs")
        # The states are phrases: with them, two columns, so the legend stays within the figure.
        ncols = 2 if (stated and claims) else min(len(handles), 4)
        fig.legend(handles=handles, loc="outside lower right", frameon=False, fontsize=8, ncols=ncols)
        # The height is the rows' plus the legend's, the rows given a floor of their own: a chart of two sets of
        # inputs under a legend of four lines would otherwise squeeze its bars into a strip.
        legend_rows = -(-len(handles) // max(ncols, 1))
        fig.set_size_inches(width, _IMPORTANCE_FRAME_IN + _LEGEND_ROW_IN * legend_rows
                            + max(_ROW_IN * max(len(shown), 1), _MIN_ROWS_IN))
        _title(fig, ax, title, subtitle, mark)
    return fig


# --- feature effects -------------------------------------------------------------------------------------


def _curve(effects: pd.DataFrame, *, method: str, input: str, output: str, round_: str | None = None) -> pd.DataFrame:
    rows = effects.loc[(effects["method"] == method) & (effects["input"] == input) & (effects["output"] == output)]
    if round_ is not None:
        rows = rows.loc[rows["round"] == round_]
    return rows.sort_values("position")


#: The ALE band's legend. The band is each bin's standard deviation of the windows' local effects, drawn around the
#: pooled curve: how much windows differ in the effect of crossing the bin. It is not the curve's uncertainty, which
#: each round's curve, drawn thin, shows (:data:`ALE_ROUNDS_LABEL`).
ALE_BAND_LABEL: str = "band: how much windows differ, not how sure the curve is"

#: Each round's curve, drawn thin where the effects hold the rounds: how much the curve itself moves between rounds.
ALE_ROUNDS_LABEL: str = "grey lines: each round's own curve"

#: The pooled curve's legend: the rounds' curves together (the explanation's pooled ALE curve).
ALE_POOLED_LABEL: str = "all rounds together"

#: The ticks' legends: an input's deciles, or, where its curve's points are whole numbers one apart
#: (``viz.views.explain.whole_number_points``), those points, drawn darker and thicker so a figure holding both
#: kinds tells them apart. Worded for what is known of the points: usually the input's values, not always.
ALE_DECILES_LABEL: str = "ticks: the input's deciles"
ALE_POINTS_LABEL: str = "ticks: the curve's points, whole numbers one apart"


def ale_curves(effects: pd.DataFrame, *, inputs: list[str], output: str, axis: str,
               deciles: dict[str, list[float]] | None = None, mark: str | None = None, columns: int = 2,
               width: float = 9.0, points: dict[str, list[float]] | None = None) -> Figure:
    """Feature effects, one panel per input: the pooled ALE curve in bold, each round's curve thin, the spread of
    the local effects (their standard deviation in each bin) as a band around the pooled curve, and ticks on its
    axis: the curve's points (``points``) where it is given them, an input whose points are whole numbers one apart
    (``viz.views.explain.ale_ticks``), else its deciles (``deciles``). ``axis`` names the effect's units. **Every
    panel shares one vertical scale**, so a small effect looks small beside a large one; the scale is labelled on the
    first column. The legend names only the marks drawn: pooled rows alone draw no round's curve, and no ``deciles``
    or ``points`` no ticks; each kind of tick drawn is named (:data:`ALE_DECILES_LABEL`, :data:`ALE_POINTS_LABEL`).
    The band is named for what it is (:data:`ALE_BAND_LABEL`): how much windows differ, not the curve's uncertainty,
    which the rounds' curves show (:data:`ALE_ROUNDS_LABEL`). The title names the output pushed towards, where it is
    a category."""
    n = max(len(inputs), 1)
    drew_rounds = drew_deciles = drew_points = False
    columns = max(1, min(columns, n))
    rows_n = int(np.ceil(n / columns))
    with rc_context(_rc()):
        fig = Figure(figsize=(width, 1.0 + 2.4 * rows_n), layout="constrained")
        grid_axes = fig.subplots(rows_n, columns, squeeze=False, sharey=True)
        axes = np.atleast_1d(grid_axes).ravel()
        for ax in axes[len(inputs):]:
            ax.set_visible(False)
        for ax, name in zip(axes, inputs):
            pooled_curve = _curve(effects, method="ale", input=name, output=output, round_=_POOLED)
            others = effects.loc[(effects["method"] == "ale") & (effects["input"] == name)
                                 & (effects["output"] == output) & (effects["round"] != _POOLED)]
            for _, one in others.groupby("round", sort=True):
                one = one.sort_values("position")
                ax.plot(one["x"], one["value"], color=palette.INK_MUTED, linewidth=0.8, alpha=0.8)
                drew_rounds = True
            x = pooled_curve["x"].to_numpy(dtype="float64")
            value = pooled_curve["value"].to_numpy(dtype="float64")
            spread = np.nan_to_num(pooled_curve["spread"].to_numpy(dtype="float64"), nan=0.0)
            ax.fill_between(x, value - spread, value + spread, color=palette.INK, alpha=palette.BAND_ALPHA,
                            linewidth=0)
            ax.plot(x, value, color=palette.INK, linewidth=2.2)
            ax.axhline(0.0, color=palette.AXIS, linewidth=0.8)
            marked = (points or {}).get(name, [])
            for point in marked:
                ax.plot([point, point], [0.0, 0.05], color=palette.INK, linewidth=2.0,
                        transform=ax.get_xaxis_transform())
                drew_points = True
            for decile in [] if marked else (deciles or {}).get(name, []):
                ax.plot([decile, decile], [0.0, 0.05], color=palette.INK_SECONDARY, linewidth=1.0,
                        transform=ax.get_xaxis_transform())
                drew_deciles = True
            ax.set_title(name, loc="left", fontsize=9)
            ax.set_xlabel(f"{name} (its own units)", fontsize=8)
            if ax in grid_axes[:, 0]:  # one shared scale: labelled once per row
                ax.set_ylabel(axis, fontsize=8)
            ax.yaxis.grid(True)
            ax.set_axisbelow(True)
        handles = [Line2D([], [], color=palette.INK, linewidth=2.2, label=ALE_POOLED_LABEL),
                   Patch(facecolor=palette.INK, alpha=palette.BAND_ALPHA, label=ALE_BAND_LABEL)]
        if drew_rounds:
            handles.append(Line2D([], [], color=palette.INK_MUTED, linewidth=0.8, label=ALE_ROUNDS_LABEL))
        if drew_deciles:
            handles.append(Line2D([], [], color=palette.INK_SECONDARY, linewidth=1.0, label=ALE_DECILES_LABEL))
        if drew_points:
            handles.append(Line2D([], [], color=palette.INK, linewidth=2.0, label=ALE_POINTS_LABEL))
        # Two columns: the band's label is a sentence, too long to share a row with three more.
        fig.legend(handles=handles, loc="outside lower center", frameon=False, fontsize=8, ncols=2)
        towards = _towards(output)
        fig.suptitle(f"How the prediction{f' of {output}' if towards else ''} changes as each input moves (ALE)",
                     x=0.01, ha="left", fontsize=12, fontweight="bold")
        if mark:
            fig.supxlabel(mark, x=0.01, ha="left", fontsize=9, color=palette.STATUS["critical"], fontweight="bold")
    return fig


def ice_panel(effects: pd.DataFrame, *, input: str, output: str, axis: str, mark: str | None = None,
              width: float = 6.5) -> Figure:
    """Centred ICE lines (one per window read) for one input, the pooled ALE curve drawn bold over them, moved to
    start where they start (its value at the grid's first point subtracted)."""
    lines = effects.loc[(effects["method"] == "ice") & (effects["input"] == input) & (effects["output"] == output)]
    pooled_curve = _curve(effects, method="ale", input=input, output=output, round_=_POOLED)
    with rc_context(_rc()):
        fig = Figure(figsize=(width, 3.6), layout="constrained")
        ax = fig.subplots()
        n_lines = 0
        for _, one in lines.groupby(["round", "participant_id", "window_start", "window_end"], sort=False,
                                    dropna=False):
            one = one.sort_values("position")
            ax.plot(one["x"], one["value"], color=palette.INK_MUTED, linewidth=0.6, alpha=0.45)
            n_lines += 1
        if len(pooled_curve):
            value = pooled_curve["value"].to_numpy(dtype="float64")
            ax.plot(pooled_curve["x"], value - value[0], color=palette.INK, linewidth=2.4)
        ax.axhline(0.0, color=palette.AXIS, linewidth=0.8)
        ax.set_xlabel(f"{input} (its own units)")
        ax.set_ylabel(axis)
        ax.yaxis.grid(True)
        ax.set_axisbelow(True)
        fig.legend(handles=[Line2D([], [], color=palette.INK_MUTED, linewidth=0.8, label="one window"),
                            Line2D([], [], color=palette.INK, linewidth=2.4,
                                   label=f"the ALE curve, {ALE_POOLED_LABEL}")],
                   loc="outside lower right", frameon=False, fontsize=8, ncols=2)
        _title(fig, ax, f"ICE: {input}",
               _parts(_towards(output), _count(n_lines, "window"), "each line from its first point"), mark)
    return fig


#: The marks of the rounds of :func:`shap_dependence`, with their colours, so a round reads without its hue.
_ROUND_MARKERS: tuple[str, ...] = ("o", "s", "^", "D", "v", "P", "X", "*")


def shap_dependence(attributions: pd.DataFrame, *, input: str, output: str, axis: str,
                    rounds: t.Mapping[str, str] | None = None, mark: str | None = None, width: float = 6.5) -> Figure:
    """An input's value against its SHAP push on each window read, coloured (and marked) by the round whose model
    read it (``rounds``: person -> round); all one colour where no round is known. The rounds' legend sits beside
    the chart, at its top, under a title saying what the colours are."""
    rows = attributions.loc[(attributions["method"] == "shap") & (attributions["axis"] == "input")
                            & (attributions["input"] == input) & (attributions["output"] == output)]
    rows = rows.loc[np.isfinite(rows["input_value"].to_numpy(dtype="float64"))]
    by = rows["participant_id"].astype(str).map(dict(rounds or {})).fillna(_POOLED)
    levels = sorted(by.unique(), key=lambda r: (not str(r).isdigit(), int(r) if str(r).isdigit() else 0, str(r)))
    colours = palette.categorical(levels) if levels else {}
    with rc_context(_rc()):
        fig = Figure(figsize=(width, 3.8), layout="constrained")
        ax = fig.subplots()
        for i, level in enumerate(levels):
            mine = rows.loc[(by == level).to_numpy(dtype=bool)]
            label = "all windows" if level == _POOLED else f"round {level}"
            ax.scatter(mine["input_value"], mine["value"], s=10, color=colours[level],
                       marker=_ROUND_MARKERS[i % len(_ROUND_MARKERS)], linewidths=0, alpha=0.75, label=label)
        ax.axhline(0.0, color=palette.AXIS, linewidth=0.8)
        ax.set_xlabel(f"{input} (its own units)")
        ax.set_ylabel(axis)
        ax.yaxis.grid(True)
        ax.set_axisbelow(True)
        if len(levels) > 1:
            fig.legend(loc="outside right upper", frameon=False, fontsize=8, ncols=1,
                       title="the round whose\nmodel predicted it", title_fontsize=8, alignment="left")
        _title(fig, ax, f"SHAP dependence: {input}",
               _parts(_towards(output), _count(len(rows), "window"), "one dot per window"), mark)
    return fig


# --- every figure of a run ------------------------------------------------------------------------------


def figure_choices(importance: pd.DataFrame, attributions: pd.DataFrame, *, top_n: int = TOP_N,
                   effects: pd.DataFrame | None = None) -> dict[str, dict]:
    """Every figure an explanation's tables give, by name, without drawing any: ``{name: about}``.

    ``about`` holds the renderer's name and its settings: what
    :func:`draw_figure` draws, and what a figure's sidecar records. One
    importance chart per (method, kind, statistic, output) of the pooled rows; a
    beeswarm and a per-person heatmap per method and output with local
    attributions; integrated gradients' and occlusion's two maps per output and,
    for the first person in sorted order, an integrated-gradients map per
    channel (any other person's is drawn by :func:`person_map`;
    :func:`map_people` lists them); with ``effects``, the pooled ALE curves of
    each output.
    """
    out: dict[str, dict] = {}
    combos = pooled(importance)[["method", "kind", "statistic", "output"]].drop_duplicates()
    for method, kind, statistic, output in combos.itertuples(index=False):
        out[_name("importance", method, kind, statistic, output)] = {
            "renderer": "importance_bars", "settings": {"method": method, "kind": kind, "statistic": statistic,
                                                        "output": output, "top_n": top_n}}
    local = attributions.loc[attributions["axis"] == "input"]
    for method, output in local[["method", "output"]].drop_duplicates().itertuples(index=False):
        out[_name("beeswarm", method, output)] = {
            "renderer": "beeswarm", "settings": {"method": method, "output": output, "top_n": top_n}}
        out[_name("people", method, output)] = {
            "renderer": "person_heatmap", "settings": {"method": method, "output": output, "top_n": top_n,
                                                       "max_people": MAX_PEOPLE}}
    gradients = attributions.loc[attributions["method"] == "integrated_gradients"]
    for output in sorted(gradients["output"].unique()):
        out[_name("ig_hours", output)] = {"renderer": "hour_channel_heatmap", "settings": {"output": output}}
        out[_name("ig_days", output)] = {"renderer": "day_channel_heatmap", "settings": {"output": output}}
        people = map_people(attributions, output=output)
        if people:
            maps = gradients.loc[(gradients["axis"] == "person_day_hour") & (gradients["output"] == output)]
            for channel in sorted(maps["input"].unique()):
                out[_name("ig_person", output, channel)] = {
                    "renderer": "person_map", "settings": {"output": output, "channel": channel, "person": people[0]}}
    occluded = attributions.loc[attributions["method"] == "occlusion"]
    for output in sorted(occluded["output"].unique()):
        for axis in ("hour", "day"):
            if (occluded["axis"] == axis).any():
                out[_name("occlusion", axis, output)] = {
                    "renderer": "channel_heatmap", "settings": {"method": "occlusion", "axis": axis, "output": output}}
    if effects is not None and len(effects):
        ale = pooled(effects.loc[effects["method"] == "ale"])
        for output in sorted(ale["output"].unique()):
            inputs = list(dict.fromkeys(ale.loc[ale["output"] == output, "input"].astype(str)))
            scale = str(ale.loc[ale["output"] == output, "scale"].iloc[0])
            out[_name("ale", output)] = {"renderer": "ale_curves",
                                         "settings": {"output": output, "inputs": inputs, "scale": scale}}
    return out


def map_people(attributions: pd.DataFrame, *, output: str) -> list[str]:
    """The people with an integrated-gradients day-by-hour map for ``output``, sorted: whom :func:`person_map` can
    draw."""
    maps = attributions.loc[(attributions["method"] == "integrated_gradients")
                            & (attributions["axis"] == "person_day_hour") & (attributions["output"] == output)]
    return sorted(str(p) for p in maps["participant_id"].dropna().unique())


def draw_figure(importance: pd.DataFrame, attributions: pd.DataFrame, about: dict, *,
                mark: str | None = None, effects: pd.DataFrame | None = None) -> Figure:
    """Draw one figure :func:`figure_choices` names, from its ``about``: its renderer at its settings, on the pooled
    rows.

    A beeswarm's axis and a per-person heatmap's colour bar name the space
    its method's attributions are in (the ``scale`` of the method's
    ``mean_abs`` importance rows).
    """
    renderer, settings = about["renderer"], dict(about["settings"])
    importance = pooled(importance)
    if renderer == "importance_bars":
        return importance_bars(importance, mark=mark, **settings)
    if renderer == "beeswarm":
        scale = importance.loc[(importance["method"] == settings["method"])
                               & (importance["statistic"] == "mean_abs"), "scale"]
        return beeswarm(attributions, scale=str(scale.iloc[0]) if len(scale) else None, mark=mark, **settings)
    if renderer == "person_heatmap":
        scale = importance.loc[(importance["method"] == settings["method"])
                               & (importance["statistic"] == "mean_abs"), "scale"]
        return person_heatmap(attributions, scale=str(scale.iloc[0]) if len(scale) else None, mark=mark,
                              **settings)
    if renderer == "hour_channel_heatmap":
        return hour_channel_heatmap(attributions, mark=mark, **settings)
    if renderer == "day_channel_heatmap":
        return day_channel_heatmap(attributions, mark=mark, **settings)
    if renderer == "channel_heatmap":
        return channel_heatmap(attributions, mark=mark, **settings)
    if renderer == "person_map":
        return person_map(attributions, participant_id=settings["person"], channel=settings["channel"],
                          output=settings["output"], mark=mark)
    if renderer == "ale_curves":
        if effects is None:
            raise ValueError("an ALE figure is drawn from the run's effects table: pass effects")
        units = {"probability": "the predicted probability", "target_units": "the predicted value"}
        return ale_curves(pooled(effects), inputs=settings["inputs"], output=settings["output"],
                          axis=f"change in {units.get(settings['scale'], settings['scale'])}", mark=mark)
    raise ValueError(f"no explanation figure is drawn by {renderer!r}")


def figure_words(about: dict) -> str:
    """What a figure of :func:`figure_choices` shows, in a reader's words (a page's choice of figure)."""
    renderer, s = about["renderer"], about["settings"]
    method = _METHOD_WORDS.get(s.get("method", "integrated_gradients"), s.get("method", ""))
    output = s.get("output")
    for_output = "" if output in (None, "*") else f", for {output}"
    if renderer == "importance_bars":
        what = "each input" if s["kind"] == "input" else "each set of inputs"
        return f"{method}: {what}, over everyone ({_STATISTIC_WORDS.get(s['statistic'], s['statistic'])}){for_output}"
    if renderer == "beeswarm":
        return f"{method}: each window's push from each input{for_output}"
    if renderer == "person_heatmap":
        return f"{method}: each person's mean push from each input{for_output}"
    if renderer == "hour_channel_heatmap":
        return f"{method}: hour of the day by channel{for_output}"
    if renderer == "day_channel_heatmap":
        return f"{method}: day of the window by channel{for_output}"
    if renderer == "channel_heatmap":
        return f"{method}: {_MAP_AXES[s['axis']][1]}{for_output}"
    if renderer == "person_map":
        return f"{method}: one person's days and hours, {s['channel']}{for_output}"
    if renderer == "ale_curves":
        return f"{_METHOD_WORDS['ale']}: how the prediction changes as each input moves{for_output}"
    return renderer


def explanation_figures(importance: pd.DataFrame, attributions: pd.DataFrame, *, mark: str | None = None,
                        effects: pd.DataFrame | None = None, top_n: int = TOP_N) -> dict[str, tuple[Figure, dict]]:
    """Every figure an explanation's tables give, by name, drawn from the pooled rows: ``{name: (figure, about)}``.

    :func:`figure_choices`, each drawn by :func:`draw_figure`; ``about`` holds
    the renderer's name and its settings, for the figure's sidecar. The rounds'
    own rows are drawn by the Explain tab, beside the pooled ones.
    """
    return {name: (draw_figure(importance, attributions, about, mark=mark, effects=effects), about)
            for name, about in figure_choices(importance, attributions, top_n=top_n, effects=effects).items()}


def _name(*parts: object) -> str:
    """A figure's file name from its parts (``figures.suggest_name``)."""
    from riseup.viz import figures

    return figures.suggest_name(*parts)
