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
  by the input's value (the SHAP "summary" plot), for the top *N* inputs;
- :func:`person_heatmap` -- people by top inputs, each cell a person's mean
  local attribution;
- :func:`hour_channel_heatmap`, :func:`day_channel_heatmap` and
  :func:`person_map` -- integrated gradients: the mean attribution per hour of
  the day and channel, per day of the window and channel, and one person's
  day-by-hour map for one channel.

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

import numpy as np
import pandas as pd
from matplotlib import rc_context
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, TwoSlopeNorm
from matplotlib.figure import Figure
from matplotlib.patches import Patch

from riseup.viz import palette
from riseup.viz.render.mpl import _rc

__all__ = [
    "TOP_N",
    "beeswarm",
    "day_channel_heatmap",
    "draw_figure",
    "explanation_figures",
    "figure_choices",
    "figure_words",
    "hour_channel_heatmap",
    "importance_bars",
    "map_people",
    "person_heatmap",
    "person_map",
]

#: How many inputs a figure draws before counting the rest: a display choice.
TOP_N: int = 20
#: How many people a heatmap draws before counting the rest.
MAX_PEOPLE: int = 40

#: The words beside each statistic's axis (``attributions``/``importance`` vocabulary).
_STATISTIC_WORDS: dict[str, str] = {
    "loss_of_score": "score lost when shuffled",
    "mean_abs": "mean |attribution|",
    "coefficient": "coefficient on the standardised input",
}
_SCALE_WORDS: dict[str, str] = {"log_odds": "log-odds", "probability": "probability",
                                "target_units": "the label's units", "standardised_input": "per SD"}
_METHOD_WORDS: dict[str, str] = {"permutation": "Permutation importance", "shap": "SHAP",
                                 "linear": "Linear terms", "integrated_gradients": "Integrated gradients"}


def _diverging() -> LinearSegmentedColormap:
    return LinearSegmentedColormap.from_list("riseup_diverging", list(palette.DIVERGING)).with_extremes(
        bad=palette.GROUND)


def _norm(values: np.ndarray) -> TwoSlopeNorm:
    """Centred on zero, symmetric: equal pushes either way get equal colours."""
    finite = np.asarray(values, dtype="float64")
    finite = finite[np.isfinite(finite)]
    bound = float(np.abs(finite).max()) if finite.size else 1.0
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

    A ``loss_of_score`` bar carries its interval as a whisker (a bar whose whisker
    crosses zero is no evidence the model relies on it); a coefficient keeps its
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
        ax.set_xlabel(f"{_STATISTIC_WORDS.get(statistic, statistic)} ({_SCALE_WORDS.get(scale, scale)})")
        if not len(shown):
            ax.text(0.5, 0.5, "nothing to draw: the model reads no input here", transform=ax.transAxes,
                    ha="center", va="center", fontsize=9, color=palette.INK_MUTED)
        _rest(ax, len(rows) - len(shown), "inputs" if kind == "input" else "sets of inputs")
        people = int(rows["n_people"].iloc[0]) if len(rows) else 0
        units = int(rows["n_units"].iloc[0]) if len(rows) else 0
        what = "inputs" if kind == "input" else "sets of inputs"
        _title(fig, ax, f"{_METHOD_WORDS.get(method, method)}: {what}",
               f"output {output} · {people:,} people · {units:,} units"
               + (" · whiskers: 95 % people-resampling interval" if statistic == "loss_of_score" else ""), mark)
    return fig


# --- local attributions of a table model -------------------------------------------------------------


def _top_inputs(local: pd.DataFrame, top_n: int) -> tuple[list[str], int]:
    order = local.groupby("input")["value"].apply(lambda v: float(np.abs(v).mean())).sort_values(ascending=False)
    return [str(i) for i in order.index[:top_n]], max(len(order) - top_n, 0)


def beeswarm(attributions: pd.DataFrame, *, method: str, output: str, scale: str | None = None,
             top_n: int = TOP_N, mark: str | None = None, width: float = 7.5) -> Figure:
    """Local attributions: one dot per unit per input, the inputs ranked by mean |attribution|, each dot coloured
    by the unit's value of the input (light low, dark high; grey where it was missing).

    ``scale`` is the space the attributions are in (the importance table's ``scale`` of the method's
    ``mean_abs`` rows), named on the axis."""
    local = attributions.loc[(attributions["method"] == method) & (attributions["axis"] == "input")
                             & (attributions["output"] == output)]
    names, n_rest = _top_inputs(local, top_n)
    cmap = ListedColormap(list(palette.SEQUENTIAL[2:]))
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
        ax.set_xlabel("attribution: push on the prediction"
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
        _title(fig, ax, f"{_METHOD_WORDS.get(method, method)}: each unit's attributions",
               f"output {output} · {n_units:,} units · one dot per unit and input", mark)
    return fig


def person_heatmap(attributions: pd.DataFrame, *, method: str, output: str, top_n: int = TOP_N,
                   max_people: int = MAX_PEOPLE, mark: str | None = None, width: float = 8.0) -> Figure:
    """People by the top inputs: each cell a person's mean local attribution, diverging and centred on zero.

    The people drawn are the ``max_people`` with the largest mean total |attribution|; the rest are counted.
    """
    local = attributions.loc[(attributions["method"] == method) & (attributions["axis"] == "input")
                             & (attributions["output"] == output)]
    names, n_rest = _top_inputs(local, top_n)
    grid = (local.loc[local["input"].isin(names)].groupby(["participant_id", "input"])["value"].mean()
            .unstack("input").reindex(columns=names))
    strength = grid.abs().sum(axis=1).sort_values(ascending=False)
    people = list(strength.index[:max_people])
    grid = grid.loc[people]
    with rc_context(_rc()):
        fig = Figure(figsize=(width, 1.6 + 0.2 * max(len(people), 1)), layout="constrained")
        ax = fig.subplots()
        image = ax.imshow(np.ma.masked_invalid(grid.to_numpy(dtype="float64")), aspect="auto", cmap=_diverging(),
                          norm=_norm(grid.to_numpy()), interpolation="nearest")
        ax.set_xticks(np.arange(len(names)), names, rotation=60, ha="right", fontsize=7)
        ax.set_yticks(np.arange(len(people)), people, fontsize=7)
        bar = fig.colorbar(image, ax=ax, pad=0.01, aspect=30)
        bar.set_label("push: blue down, red up", fontsize=8)
        _rest(ax, max(len(strength) - len(people), 0), "people")
        _title(fig, ax, f"{_METHOD_WORDS.get(method, method)}: per person",
               f"output {output} · {len(people)} of {len(strength)} people · the top {len(names)} inputs"
               + (f" of {len(names) + n_rest}" if n_rest else ""), mark)
    return fig


# --- integrated gradients ------------------------------------------------------------------------


def _axis_grid(attributions: pd.DataFrame, axis: str, output: str) -> pd.DataFrame:
    """Channels by positions: the mean over units of the per-unit sums, over the units that observed the cell."""
    rows = attributions.loc[(attributions["method"] == "integrated_gradients") & (attributions["axis"] == axis)
                            & (attributions["output"] == output)]
    return rows.groupby(["input", "position"])["value"].mean().unstack("position")


def _channel_heatmap(attributions: pd.DataFrame, *, axis: str, output: str, xlabel: str, title: str,
                     mark: str | None, width: float) -> Figure:
    grid = _axis_grid(attributions, axis, output)
    with rc_context(_rc()):
        fig = Figure(figsize=(width, 1.8 + 0.45 * max(len(grid), 1)), layout="constrained")
        ax = fig.subplots()
        values = grid.to_numpy(dtype="float64")
        image = ax.imshow(np.ma.masked_invalid(values), aspect="auto", cmap=_diverging(), norm=_norm(values),
                          interpolation="nearest")
        ax.set_yticks(np.arange(len(grid)), [str(c) for c in grid.index], fontsize=8)
        positions = [int(p) for p in grid.columns]
        step = max(1, len(positions) // 12)
        ax.set_xticks(np.arange(len(positions))[::step], [str(p) for p in positions][::step], fontsize=8)
        ax.set_xlabel(xlabel)
        bar = fig.colorbar(image, ax=ax, pad=0.01, aspect=20)
        bar.set_label("push: blue down, red up", fontsize=8)
        fig.legend(handles=[Patch(facecolor=palette.GROUND, edgecolor=palette.AXIS, label="nothing observed")],
                   loc="outside lower right", frameon=False, fontsize=8)
        _title(fig, ax, title, f"output {output} · the mean over units · a masked slot gets no attribution", mark)
    return fig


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
        ax.set_xticks(np.arange(0, hours, 3), [f"{h:02d}" for h in range(0, hours, 3)], fontsize=8)
        ax.set_xlabel("hour of the day")
        bar = fig.colorbar(image, ax=ax, pad=0.01, aspect=20)
        bar.set_label("push: blue down, red up", fontsize=8)
        fig.legend(handles=[Patch(facecolor=palette.GROUND, edgecolor=palette.AXIS, label="nothing observed")],
                   loc="outside lower right", frameon=False, fontsize=8)
        _title(fig, ax, f"Integrated gradients: {participant_id}, {channel}",
               f"output {output} · the mean over this person's units at each day and hour", mark)
    return fig


# --- every figure of a run ------------------------------------------------------------------------------


def figure_choices(importance: pd.DataFrame, attributions: pd.DataFrame, *,
                   top_n: int = TOP_N) -> dict[str, dict]:
    """Every figure an explanation's tables give, by name, without drawing any: ``{name: about}``.

    ``about`` holds the renderer's name and its settings: what
    :func:`draw_figure` draws, and what a figure's sidecar records. One
    importance chart per (method, kind, statistic, output) present; a beeswarm
    and a per-person heatmap per method and output with local attributions;
    integrated gradients' two heatmaps per output and, for the first person in
    sorted order, a map per channel (any other person's is drawn by
    :func:`person_map`; :func:`map_people` lists them).
    """
    out: dict[str, dict] = {}
    combos = importance[["method", "kind", "statistic", "output"]].drop_duplicates()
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
    return out


def map_people(attributions: pd.DataFrame, *, output: str) -> list[str]:
    """The people with an integrated-gradients day-by-hour map for ``output``, sorted: whom :func:`person_map` can
    draw."""
    maps = attributions.loc[(attributions["method"] == "integrated_gradients")
                            & (attributions["axis"] == "person_day_hour") & (attributions["output"] == output)]
    return sorted(str(p) for p in maps["participant_id"].dropna().unique())


def draw_figure(importance: pd.DataFrame, attributions: pd.DataFrame, about: dict, *,
                mark: str | None = None) -> Figure:
    """Draw one figure :func:`figure_choices` names, from its ``about``: its renderer at its settings.

    A beeswarm's axis names the space its method's attributions are in (the
    ``scale`` of the method's ``mean_abs`` importance rows).
    """
    renderer, settings = about["renderer"], dict(about["settings"])
    if renderer == "importance_bars":
        return importance_bars(importance, mark=mark, **settings)
    if renderer == "beeswarm":
        scale = importance.loc[(importance["method"] == settings["method"])
                               & (importance["statistic"] == "mean_abs"), "scale"]
        return beeswarm(attributions, scale=str(scale.iloc[0]) if len(scale) else None, mark=mark, **settings)
    if renderer == "person_heatmap":
        return person_heatmap(attributions, mark=mark, **settings)
    if renderer == "hour_channel_heatmap":
        return hour_channel_heatmap(attributions, mark=mark, **settings)
    if renderer == "day_channel_heatmap":
        return day_channel_heatmap(attributions, mark=mark, **settings)
    if renderer == "person_map":
        return person_map(attributions, participant_id=settings["person"], channel=settings["channel"],
                          output=settings["output"], mark=mark)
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
    if renderer == "person_map":
        return f"{method}: one person's days and hours, {s['channel']}{for_output}"
    return renderer


def explanation_figures(importance: pd.DataFrame, attributions: pd.DataFrame, *, mark: str | None = None,
                        top_n: int = TOP_N) -> dict[str, tuple[Figure, dict]]:
    """Every figure an explanation's tables give, by name, drawn: ``{name: (figure, about)}``.

    :func:`figure_choices`, each drawn by :func:`draw_figure`; ``about`` holds
    the renderer's name and its settings, for the figure's sidecar.
    """
    return {name: (draw_figure(importance, attributions, about, mark=mark), about)
            for name, about in figure_choices(importance, attributions, top_n=top_n).items()}


def _name(*parts: object) -> str:
    """A figure's file name from its parts (``figures.suggest_name``)."""
    from riseup.viz import figures

    return figures.suggest_name(*parts)
