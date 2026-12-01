"""Matplotlib figures, drawn from view models.

**Three rules, each held by a test.**

1. **No ``pyplot``.** Figures are built as :class:`matplotlib.figure.Figure`
   objects. ``pyplot`` keeps every figure in a global registry until someone
   closes it, and an app that re-runs its script on every click grows that
   registry without bound. A bare ``Figure`` is freed like any other object,
   and ``st.pyplot(fig)`` takes it as it is.
2. **No file access.** A renderer returns a figure; saving one is
   :func:`riseup.viz.figures.save_figure`. So a figure is drawn the same way
   whether it is shown, saved, or put in a paper.
3. **Colours come from :mod:`riseup.viz.palette`** and nowhere else.

**Counts stay visible.** A chart shows what was measured *and* what was not:
the subtitle always says how many people the chart covers out of how many
there are, and a bar chart draws "Missing" and "Differs between visits" as
grey bars, so absence is on the chart rather than in small print.

Everything here decides only how a figure looks. The figure size, the date
binning rule and the histogram bin rule are defaulted display choices, never
values that change what a stored number means.
"""

from __future__ import annotations

import functools

import numpy as np
import pandas as pd
from matplotlib import dates as mdates
from matplotlib import font_manager
from matplotlib import rc_context
from matplotlib.figure import Figure

from matplotlib.colors import LinearSegmentedColormap
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.patches import Rectangle

from riseup.viz import palette
from riseup.viz.views import cohort
from riseup.viz.views import cohort_summary as cohort_summary_view
from riseup.viz.views import actigram as actigram_view
from riseup.viz.views import coverage as coverage_view
from riseup.viz.views import features as features_view
from riseup.viz.views import raw as raw_view
from riseup.viz.views import recording as recording_view
from riseup.viz.views import sleep as sleep_view
from riseup.viz.views import signals as signals_view
from riseup.viz.views import split_example as split_example_view
from riseup.viz.views import split_use as split_use_view
from riseup.viz.views import windowing_example as windowing_example_view

#: Each wear state's code in an actigram row, keyed as ``palette.WEAR`` is.
_WEAR_CODES: dict = {None: recording_view.WEAR_UNKNOWN, False: recording_view.NOT_WORN,
                     True: recording_view.WORN}

#: Figure size in inches. A display choice; every renderer takes a ``figsize``.
FIGSIZE: tuple[float, float] = (6.4, 4.0)

#: The app's sans-serif stack, most preferred first. Only the installed ones
#: are handed to matplotlib (see :func:`_font_family`), because it logs a
#: warning for every family it cannot find.
FONT_STACK: tuple[str, ...] = (
    "Inter",
    "Helvetica Neue",
    "Helvetica",
    "Segoe UI",
    "Arial",
    "DejaVu Sans",
)

#: A date column spanning more than this many years is counted per year,
#: otherwise per month: a cohort's birth dates can span decades, and hundreds
#: of monthly bars would show nothing.
YEARLY_AFTER_YEARS: float = 3.0

#: Classes :func:`column_distribution` can draw. The rest are withheld (free
#: text, identifiers, many-level text) or have nothing to plot (empty,
#: constant); a page shows their counts as text instead.
DRAWABLE_CLASSES: frozenset[str] = frozenset(
    {cohort.BINARY, cohort.CATEGORICAL, cohort.CONTINUOUS, cohort.DATE}
)

MISSING_LABEL: str = "Missing"
#: The people whose rows hold different values, said without judging them: for
#: a column meant to change between visits (a severity score), a difference is
#: not an error.
CONFLICT_LABEL: str = "Differs between visits"


@functools.cache
def _font_family() -> tuple[str, ...]:
    installed = {f.name for f in font_manager.fontManager.ttflist}
    found = tuple(name for name in FONT_STACK if name in installed)
    return found or ("DejaVu Sans",)


def _rc() -> dict:
    """Style applied while a figure is built -- a context, never global state."""
    return {
        "font.family": list(_font_family()),
        "font.size": 10,
        "text.color": palette.INK,
        "axes.labelcolor": palette.INK_SECONDARY,
        "axes.edgecolor": palette.AXIS,
        "axes.facecolor": palette.GROUND,
        "figure.facecolor": palette.GROUND,
        "savefig.facecolor": palette.GROUND,
        "xtick.color": palette.INK_MUTED,
        "ytick.color": palette.INK_MUTED,
        "xtick.labelcolor": palette.INK_SECONDARY,
        "ytick.labelcolor": palette.INK_SECONDARY,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "grid.color": palette.GRID,
        "grid.linewidth": 0.8,
    }


def format_level(value: object) -> str:
    """``1.0`` -> ``"1"``: a whole-number code stored as a decimal prints whole."""
    if isinstance(value, (float, np.floating)) and float(value).is_integer():
        return str(int(value))
    return str(value)


def count_line(d: cohort.ColumnDescription) -> str:
    """The subtitle: how many people (or visits) the figure covers, out of how many.

    ``"120 of 150 people · 40 whose value differs between visits · 1 missing"``. Public
    so a page showing no figure says the same sentence.
    """
    parts = [f"{d.n_filled:,} of {d.n_participants:,} {d.unit}"]
    if d.n_disagree:
        parts.append(f"{d.n_disagree:,} whose value differs between visits")
    if d.n_missing:
        parts.append(f"{d.n_missing:,} missing")
    if d.n_unreadable:
        parts.append(f"{d.n_unreadable:,} not a valid date")
    return " · ".join(parts)


def _title(fig: Figure, d: cohort.ColumnDescription) -> None:
    fig.suptitle(d.column, x=0.02, ha="left", fontsize=12, fontweight="bold")
    fig.text(0.02, 0.905, count_line(d), ha="left", va="top",
             fontsize=9, color=palette.INK_SECONDARY)


def can_draw(description: cohort.ColumnDescription) -> bool:
    """Whether :func:`column_distribution` has something to draw.

    ``False`` for a withheld or an empty/constant class, and for a drawable
    class where nobody has an agreed value (every filled person's visits differ).
    """
    if description.column_class not in DRAWABLE_CLASSES:
        return False
    if description.column_class in (cohort.CONTINUOUS, cohort.DATE):
        return description.values is not None and len(description.values) > 0
    return description.n_filled > 0


def column_distribution(
    description: cohort.ColumnDescription, *, figsize: tuple[float, float] = FIGSIZE
) -> Figure:
    """The distribution of one participants column, over people or visits.

    Counted in the description's ``unit``: each person once, or each visit (a
    row of the participants file) once; the axes and the subtitle say which.

    - **binary / categorical** -- horizontal bars, most frequent first, each
      labelled with its count and share of *all* participants; "Differs
      between visits" and "Missing" follow as grey bars, so the bars add up to
      the whole cohort.
    - **continuous** -- a histogram (numpy's ``"auto"`` bins) with the median
      marked. A histogram has no "missing" bin, so those counts are in the
      subtitle.
    - **date** -- people (or visits) per month, or per year past
      :data:`YEARLY_AFTER_YEARS`, empty periods drawn as zero.

    Parameters
    ----------
    description : riseup.viz.views.cohort.ColumnDescription
    figsize : tuple of float, optional

    Returns
    -------
    matplotlib.figure.Figure

    Raises
    ------
    ValueError
        When :func:`can_draw` is ``False`` -- a withheld column never reaches
        a chart, and an empty one would be a chart of nothing.
    """
    if not can_draw(description):
        raise ValueError(
            f"'{description.column}' ({description.column_class}) has nothing to draw: "
            + (
                "its values are withheld."
                if description.column_class in cohort.WITHHELD_CLASSES
                else "no person has a value it can be drawn from."
            )
        )
    with rc_context(_rc()):
        fig = Figure(figsize=figsize, layout="constrained")
        fig.get_layout_engine().set(rect=(0, 0, 1, 0.86))
        ax = fig.subplots()
        if description.column_class == cohort.CONTINUOUS:
            _histogram(ax, description)
        elif description.column_class == cohort.DATE:
            _date_bars(ax, description)
        else:
            _level_bars(ax, description)
        _title(fig, description)
    return fig


def _level_bars(ax, d: cohort.ColumnDescription) -> None:
    labels = [format_level(v) for v in d.levels["level"]]
    counts = list(d.levels["count"])
    colours = [palette.CATEGORICAL[0]] * len(counts)
    for label, n in ((CONFLICT_LABEL, d.n_disagree), (MISSING_LABEL, d.n_missing)):
        if n:
            labels.append(label)
            counts.append(n)
            colours.append(palette.AXIS)

    y = np.arange(len(counts))
    ax.barh(y, counts, color=colours, height=0.72)
    ax.set_yticks(y, labels)
    ax.invert_yaxis()  # most frequent at the top
    ax.set_xlabel(d.unit)
    ax.xaxis.grid(True)
    ax.set_axisbelow(True)
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="y", length=0)
    total = d.n_participants or 1
    right = max(counts)
    for yi, n in zip(y, counts):
        ax.text(n + right * 0.01, yi, f"{n:,} ({100 * n / total:.0f}%)",
                va="center", ha="left", fontsize=9, color=palette.INK_SECONDARY)
    ax.set_xlim(0, right * 1.18)


def _histogram(ax, d: cohort.ColumnDescription) -> None:
    values = d.values.to_numpy(dtype="float64")
    edges = np.histogram_bin_edges(values, bins="auto")
    ax.hist(values, bins=edges, color=palette.CATEGORICAL[0],
            edgecolor=palette.GROUND, linewidth=1.0)
    median = float(np.median(values))
    ax.axvline(median, color=palette.INK, linestyle="--", linewidth=1.2)
    ax.annotate(f"median {median:,.4g}", xy=(median, 1), xycoords=("data", "axes fraction"),
                xytext=(4, -2), textcoords="offset points", va="top",
                fontsize=9, color=palette.INK)
    ax.set_ylabel(d.unit)
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)


def _date_bars(ax, d: cohort.ColumnDescription) -> None:
    dates = pd.to_datetime(d.values)
    span_years = (dates.max() - dates.min()).days / 365.25
    freq = "Y" if span_years > YEARLY_AFTER_YEARS else "M"
    periods = dates.dt.to_period(freq)
    full = pd.period_range(periods.min(), periods.max(), freq=freq)
    counts = periods.value_counts().reindex(full, fill_value=0)
    starts = full.to_timestamp(how="start")
    widths = (full.to_timestamp(how="end") - starts).days.to_numpy() * 0.85
    ax.bar(starts, counts.to_numpy(), width=widths, align="edge",
           color=palette.CATEGORICAL[0])
    locator = mdates.AutoDateLocator()
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
    ax.set_ylabel(f"{d.unit} per year" if freq == "Y" else f"{d.unit} per month")
    ax.yaxis.grid(True)
    ax.set_axisbelow(True)


# ---------------------------------------------------------------------------
# Recording: the Signal view
# ---------------------------------------------------------------------------

#: Height of one channel panel, and of one strip lane, in inches.
PANEL_HEIGHT: float = 1.6
LANE_HEIGHT: float = 0.28

_WEAR_SWATCH = {
    signals_view.WORN: palette.WEAR[True],
    signals_view.NOT_WORN: palette.WEAR[False],
    signals_view.WEAR_UNKNOWN: palette.WEAR[None],
}


def _runs(codes: pd.Series, step: pd.Timedelta) -> list[tuple[pd.Timestamp, pd.Timedelta, object]]:
    """Consecutive equal values on a regular grid, as ``(start, width, value)``."""
    if codes.empty:
        return []
    values = codes.astype(object).where(codes.notna(), None).to_list()
    index = codes.index
    out, first = [], 0
    for i in range(1, len(values) + 1):
        if i == len(values) or values[i] != values[first] or index[i] - index[i - 1] != step:
            out.append((index[first], index[i - 1] - index[first] + step, values[first]))
            first = i
    return out


def _panel_title(ax, label: str, *, subtitle: str | None = None) -> None:
    """Name a panel above it rather than beside it, so the plot keeps the figure's width.

    A long label set beside a panel (``set_ylabel`` turned flat) takes the same
    left margin from every panel of the figure. Above the panel it takes a line.
    ``subtitle`` (the figure's own line: the hours shown, the feature set) sits
    at the right of the first panel's title line.
    """
    ax.set_title(label, loc="left", fontsize=8.5, color=palette.INK)
    if subtitle:
        ax.set_title(subtitle, loc="right", fontsize=8, color=palette.INK_SECONDARY)


def _lane(ax, y: float, spans, colour: str, *, hatch: str | None = None, alpha: float = 1.0,
          axis: "actigram_view.FoldedAxis | None" = None):
    """Draw ``[(start, width), ...]`` as one horizontal lane at height ``y``.

    On a folded ``axis`` each span is placed by the axis's own mapping, so one
    that crosses a fold narrows with it.
    """
    if not spans:
        return
    if axis is not None:
        bars = []
        for start, width in spans:
            x0, x1 = axis.x([start, pd.Timestamp(start) + width])
            bars.append((x0, x1 - x0))
    else:
        bars = [(mdates.date2num(s), w / pd.Timedelta(days=1)) for s, w in spans]
    ax.broken_barh(
        bars,
        (y - 0.4, 0.8),
        facecolors=colour,
        # A hatch is drawn in the edge colour: white lines over the fill, so
        # "not known" reads as textured grey rather than as plain grey.
        edgecolor=palette.GROUND if hatch else "none",
        hatch=hatch,
        linewidth=0,
        alpha=alpha,
    )


def _legend_patch(swatch: palette.Swatch) -> Patch:
    return Patch(facecolor=swatch.colour, hatch=swatch.hatch,
                 edgecolor=palette.GROUND if swatch.hatch else "none", label=swatch.label)


def _signal_lanes(window: signals_view.SignalWindow, *, sleep: bool, stages: bool, labels: bool,
                  valid_days: bool) -> tuple[list[str], dict[str, bool]]:
    """The strip's lanes, top to bottom, and which overlays are really drawn."""
    shown = {
        "sleep": sleep and len(window.sleep_episodes) > 0,
        "stages": stages and window.has_stages,
        "labels": labels and len(window.labels) > 0,
        "valid_days": valid_days and len(window.valid_days) > 0,
        "sessions": len(window.sessions) > 0,
    }
    lanes = (["Session"] if shown["sessions"] else []) + ["Wear"]
    for key, name in (("sleep", "Sleep window"), ("stages", "Sleep stage"),
                      ("labels", "Label"), ("valid_days", "Valid day")):
        if shown[key]:
            lanes.append(name)
    return lanes, shown


def signal_figure_height(window: signals_view.SignalWindow, **overlays: bool) -> float:
    """The height :func:`signal_figure` gives ``window``, in inches."""
    flags = {k: overlays.get(k, True) for k in ("sleep", "stages", "labels", "valid_days")}
    lanes, _ = _signal_lanes(window, **flags)
    return PANEL_HEIGHT * len(window.panels) + LANE_HEIGHT * len(lanes) + 0.2 + 1.3


def signal_figure(
    window: signals_view.SignalWindow,
    *,
    sleep: bool = True,
    stages: bool = True,
    labels: bool = True,
    valid_days: bool = True,
    width: float = 10.0,
    ylims: dict[str, tuple[float, float]] | None = None,
    into=None,
    title: str | None = None,
) -> Figure:
    """Channels stacked on one time axis, with the strips that say how to read them.

    One panel per channel -- never a second y-axis -- then a strip panel whose
    lanes are, top to bottom: wear (three states, "not known" hatched), sleep
    episodes, staged sleep (where the source stages sleep), labels, and day
    validity. Sleep windows are also shaded behind every channel. A missing
    epoch is a gap in the line, never a joined segment.

    The wear lane is always drawn. The other overlays can be switched off, and
    are left out anyway where the recording has nothing for them (no stager,
    no labels, no ``daily`` table) rather than drawn as empty lanes.

    Where the recording has two or more sessions, a **session** lane tops the
    strip with each session's id on it, and every boundary between sessions
    inside the window is a dashed line through every panel -- so a window
    that crosses from one deployment into the next says so.

    ``ylims`` fixes a channel's value range (a comparison shares one across
    people); ``into`` draws into a given sub-figure instead of a new figure.
    """
    lanes, shown = _signal_lanes(window, sleep=sleep, stages=stages, labels=labels,
                                 valid_days=valid_days)
    sleep, stages, labels, valid_days, sessions = (
        shown["sleep"], shown["stages"], shown["labels"], shown["valid_days"], shown["sessions"]
    )

    n = len(window.panels)
    heights = [PANEL_HEIGHT] * n + [LANE_HEIGHT * len(lanes) + 0.2]
    step = pd.Timedelta(window.epoch_length_s, unit="s")
    legend: dict[str, Patch | Line2D] = {}

    with rc_context(_rc()):
        fig = into if into is not None else Figure(
            figsize=(width, sum(heights) + 1.3), layout="constrained"
        )
        axes = fig.subplots(n + 1, 1, sharex=True, height_ratios=heights)
        for ax, panel in zip(axes[:n], window.panels):
            ax.plot(panel.values.index, panel.values.to_numpy(),
                    color=palette.CATEGORICAL[0], linewidth=0.8)
            if ylims and panel.channel in ylims:
                ax.set_ylim(*ylims[panel.channel])
            ax.set_ylabel(panel.label, fontsize=8, rotation=0, ha="right", va="center")
            ax.yaxis.grid(True)
            ax.set_axisbelow(True)
            for onset, wake in zip(window.sleep_episodes["onset"], window.sleep_episodes["wake"]):
                if not sleep:
                    break
                ax.axvspan(onset, wake, color=palette.SLEEP_EPISODE.colour,
                           alpha=palette.BAND_ALPHA, linewidth=0)

        strip = axes[n]
        y = {name: len(lanes) - 1 - i for i, name in enumerate(lanes)}
        if sessions:
            for i, s in window.sessions.iterrows():
                _lane(strip, y["Session"], [(s["start"], s["end"] - s["start"])],
                      palette.SESSION_SHADES[i % 2])
                strip.text(mdates.date2num(max(s["start"], window.start)), y["Session"],
                           f" {s['session_id']}", va="center", ha="left", fontsize=7,
                           color=palette.INK, clip_on=True)
        for b in window.session_boundaries:
            for ax in axes:
                ax.axvline(b, color=palette.INK_MUTED, linestyle="--", linewidth=0.8)
        if window.session_boundaries:
            legend.setdefault("Session boundary", Line2D([], [], color=palette.INK_MUTED,
                                                         linestyle="--", linewidth=0.8,
                                                         label="Session boundary"))
        for start, width_, code in _runs(window.wear, step):
            swatch = _WEAR_SWATCH.get(code)
            if swatch is None:
                continue
            _lane(strip, y["Wear"], [(start, width_)], swatch.colour, hatch=swatch.hatch)
            legend.setdefault(swatch.label, _legend_patch(swatch))
        episodes = [(o, w - o) for o, w in zip(window.sleep_episodes["onset"], window.sleep_episodes["wake"])]
        if sleep:
            _lane(strip, y["Sleep window"], episodes, palette.SLEEP_EPISODE.colour)
            legend.setdefault(palette.SLEEP_EPISODE.label,
                              Patch(facecolor=palette.SLEEP_EPISODE.colour, label=palette.SLEEP_EPISODE.label))
        if stages:
            for start, width_, stage in _runs(window.stages, step):
                if stage is None:
                    continue
                swatch = palette.SLEEP_STAGE.get(stage)
                if swatch is None:
                    continue
                _lane(strip, y["Sleep stage"], [(start, width_)], swatch.colour)
                legend.setdefault(swatch.label, Patch(facecolor=swatch.colour, label=swatch.label))
        if labels:
            colours = palette.label_colours(list(window.label_states)) if window.label_states else {}
            for start, end, state in zip(window.labels["start"], window.labels["end"], window.labels["state"]):
                colour = colours.get(state, palette.OTHER.colour)
                _lane(strip, y["Label"], [(start, end - start)], colour)
                legend.setdefault(f"label: {state}", Patch(facecolor=colour, label=f"Label: {state}"))
        if valid_days:
            for day, valid in zip(window.valid_days["date"], window.valid_days["is_valid_day"]):
                swatch = palette.DAY_VALIDITY[bool(valid) if pd.notna(valid) else False]
                _lane(strip, y["Valid day"], [(day, pd.Timedelta(days=1))], swatch.colour)
                legend.setdefault(swatch.label, Patch(facecolor=swatch.colour, label=swatch.label))

        strip.set_yticks(list(y.values()), list(y.keys()), fontsize=8)
        strip.set_ylim(-0.6, len(lanes) - 0.4)
        strip.tick_params(axis="y", length=0)
        strip.spines["left"].set_visible(False)
        strip.set_xlim(window.start, window.end)
        locator = mdates.AutoDateLocator()
        strip.xaxis.set_major_locator(locator)
        strip.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))

        fig.suptitle(title or window.participant_id, x=0.01, ha="left", fontsize=12, fontweight="bold")
        last = window.end - pd.Timedelta(days=1)
        span = (f"{window.start:%Y-%m-%d}" if last == window.start
                else f"{window.start:%Y-%m-%d} to {last:%Y-%m-%d}")
        axes[0].set_title(f"{span} · {_resolution(window.epoch_length_s)} epochs",
                          loc="left", fontsize=9, color=palette.INK_SECONDARY)
        if legend:
            fig.legend(handles=list(legend.values()), loc="outside lower center",
                       ncols=min(len(legend), 5), frameon=False, fontsize=8)
    return fig


# ---------------------------------------------------------------------------
# Recording: the actigram
# ---------------------------------------------------------------------------

#: Height of one actigram row in inches, and the figure's height bounds. A
#: year of AoU is 365 rows; the figure grows with the rows up to a ceiling,
#: past which rows thin (``recording.LEGIBLE_DAYS`` keeps a long recording
#: under it unless the reader asks for more).
ROW_HEIGHT: float = 0.16
MIN_HEIGHT: float = 3.0
MAX_HEIGHT: float = 16.0

#: A short stretch zooms in: rows share this many inches, never thinner than
#: :data:`ROW_HEIGHT` nor thicker than :data:`MAX_ROW_HEIGHT`, so two weeks
#: fill a readable figure instead of a strip.
ROW_FILL: float = 6.0
MAX_ROW_HEIGHT: float = 0.4


def _row_height(n_rows: int, *, fill: float, least: float, most: float) -> float:
    """Inches per row: ``fill`` shared among the rows, within ``[least, most]``."""
    return float(np.clip(fill / max(n_rows, 1), least, most))

_GAP_SWATCH = {
    actigram_view.GAP_NO_DEVICE: palette.GAP["episodic"],
    actigram_view.GAP_NO_DATA: palette.GAP["continuous"],
    actigram_view.GAP_UNDECLARED: palette.GAP[None],
}


def _code_runs(codes: np.ndarray, wanted: int) -> list[tuple[int, int]]:
    """``(start, length)`` of each run of ``wanted`` in a 1-D array."""
    hit = np.concatenate([[False], codes == wanted, [False]])
    edges = np.flatnonzero(hit[1:] != hit[:-1])
    return [(int(a), int(b - a)) for a, b in zip(edges[::2], edges[1::2])]


def _expand_rows(gram: actigram_view.Actigram) -> list[tuple[str, object]]:
    """Rows as drawn: a day, one row per uncollapsed missing day, one divider per collapsed gap."""
    out: list[tuple[str, object]] = []
    for row in gram.rows:
        if isinstance(row, actigram_view.DayRow):
            out.append(("day", row))
        elif row.collapsed:
            out.append(("divider", row))
        else:
            for i in range(row.n_days):
                out.append(("missing", (row, row.first_date + pd.Timedelta(days=i))))
    return out


def _gap_text(row: actigram_view.GapRow) -> str:
    swatch = _GAP_SWATCH[row.kind]
    days = f"{row.n_days:,} day" + ("s" if row.n_days != 1 else "")
    return f"{days}: {swatch.label.lower()}"


def actigram_figure_height(gram: actigram_view.Actigram) -> float:
    """The height :func:`actigram_figure` gives ``gram``, in inches."""
    n = len(_expand_rows(gram))
    row = _row_height(n, fill=ROW_FILL, least=ROW_HEIGHT, most=MAX_ROW_HEIGHT)
    return float(np.clip(row * n + 1.8, MIN_HEIGHT, MAX_HEIGHT))


def actigram_figure(
    gram: actigram_view.Actigram, *, width: float = 11.0, into=None, title: str | None = None
) -> Figure:
    """Days down, clock time across: the channel on the left, wear on the right.

    - **Activity** is colour on the sequential ramp, over the scale recorded
      on ``gram.scale`` and printed under the colour bar.
    - **Padding** -- a slot of a recorded day with no epoch -- is dotted grey.
      An epoch that exists but has no value for *this* channel (an hour with
      heart rate and no steps) is left white, and the legend says so.
    - **Wear** has its own grid on the same rows: worn, not worn, and not
      known (hatched), with padding dotted as on the left.
    - **Sleep windows** are outlined on the activity grid.
    - A **gap** is drawn by its kind: a collapsed divider says how many days
      and why ("no device issued", "no data recorded"); an uncollapsed one is
      empty rows in the gap colour.
    - **Labels** (left strip) and **day validity** (right strip) appear only
      where the recording has them.
    """
    rows = _expand_rows(gram)
    n_rows = len(rows)
    per_day = gram.epochs_per_day
    has_labels = any(isinstance(r, actigram_view.DayRow) and r.label_state for _, r in
                     [(k, v) for k, v in rows if k == "day"])
    has_valid = any(k == "day" and v.is_valid_day is not None for k, v in rows)

    cols, ratios = [], []
    if has_labels:
        cols.append("labels"); ratios.append(0.25)
    cols.append("activity"); ratios.append(6.0)
    cols.append("wear"); ratios.append(2.4)
    if has_valid:
        cols.append("valid"); ratios.append(0.25)

    activity = np.full((n_rows, per_day), np.nan)
    wear = np.full((n_rows, per_day), np.nan)
    for i, (kind, row) in enumerate(rows):
        if kind == "day":
            activity[i] = row.values
            codes = row.wear.astype(float)
            codes[row.wear == actigram_view.NO_EPOCH] = np.nan
            wear[i] = codes
    shown = np.log1p(np.clip(activity, 0, None)) if gram.scale.log else activity

    height = actigram_figure_height(gram)
    legend: dict[str, Patch] = {}
    with rc_context(_rc()):
        fig = into if into is not None else Figure(figsize=(width, height), layout="constrained")
        axes = dict(zip(cols, fig.subplots(1, len(cols), sharey=True, width_ratios=ratios)))
        extent = (0, per_day, n_rows, 0)

        ax = axes["activity"]
        cmap = LinearSegmentedColormap.from_list("riseup_sequential", palette.SEQUENTIAL)
        image = ax.imshow(shown, aspect="auto", interpolation="nearest", cmap=cmap,
                          vmin=gram.scale.vmin, vmax=gram.scale.vmax, extent=extent)
        wax = axes["wear"]
        # One colour per wear code, in code order; the codes are consecutive
        # integers, so each takes one bin of the colormap.
        order = sorted(_WEAR_CODES, key=_WEAR_CODES.get)
        wear_cmap = ListedColormap([palette.WEAR[state].colour for state in order])
        wax.imshow(wear, aspect="auto", interpolation="nearest", cmap=wear_cmap,
                   vmin=_WEAR_CODES[order[0]] - 0.5, vmax=_WEAR_CODES[order[-1]] + 0.5, extent=extent)

        for i, (kind, row) in enumerate(rows):
            if kind == "day":
                for start, length in _code_runs(row.wear, actigram_view.NO_EPOCH):
                    for target in (ax, wax):
                        target.add_patch(Rectangle((start, i), length, 1, facecolor=palette.PADDING.colour,
                                                   hatch=palette.PADDING.hatch, edgecolor=palette.INK_MUTED,
                                                   linewidth=0))
                    legend.setdefault(palette.PADDING.label, _legend_patch_dotted(palette.PADDING))
                for start, length in _code_runs(row.wear, actigram_view.WEAR_UNKNOWN):
                    wax.add_patch(Rectangle((start, i), length, 1, facecolor="none",
                                            hatch=palette.WEAR[None].hatch, edgecolor=palette.GROUND,
                                            linewidth=0))
            else:
                gap = row if kind == "divider" else row[0]
                swatch = _GAP_SWATCH[gap.kind]
                for target in (ax, wax):
                    target.add_patch(Rectangle((0, i), per_day, 1, facecolor=swatch.colour, linewidth=0))
                if kind == "divider":
                    ax.axhline(i, color=palette.AXIS, linewidth=0.6)
                    ax.axhline(i + 1, color=palette.AXIS, linewidth=0.6)
                    ax.text(per_day / 2, i + 0.5, _gap_text(gap), ha="center", va="center",
                            fontsize=8, color=palette.INK_SECONDARY)
                else:
                    legend.setdefault(swatch.label, Patch(facecolor=swatch.colour, label=swatch.label))

        row_of = {v.date: i for i, (k, v) in enumerate(rows) if k == "day"}
        for mark in gram.sleep:
            i = row_of.get(mark.date)
            if i is None:
                continue
            ax.add_patch(Rectangle((mark.start * per_day, i + 0.08), (mark.stop - mark.start) * per_day,
                                   0.84, facecolor="none", edgecolor=palette.SLEEP_EPISODE.colour,
                                   linewidth=1.1))
        if gram.sleep:
            legend.setdefault(palette.SLEEP_EPISODE.label,
                              Patch(facecolor="none", edgecolor=palette.SLEEP_EPISODE.colour,
                                    label=palette.SLEEP_EPISODE.label))
        no_value = np.isnan(activity) & ~np.isnan(wear)
        if no_value.any():
            legend.setdefault("No value", Patch(facecolor=palette.GROUND, edgecolor=palette.AXIS,
                                                linewidth=0.8, label=f"No {gram.channel} value"))
        for state in (None, False, True):
            if np.any(wear == _WEAR_CODES[state]):
                legend.setdefault(palette.WEAR[state].label, _legend_patch(palette.WEAR[state]))

        if has_labels:
            lax = axes["labels"]
            colours = palette.label_colours(list(gram.label_states)) if gram.label_states else {}
            for i, (kind, row) in enumerate(rows):
                if kind == "day" and row.label_state:
                    colour = colours.get(row.label_state, palette.OTHER.colour)
                    lax.add_patch(Rectangle((0, i), 1, 1, facecolor=colour, linewidth=0))
                    legend.setdefault(f"label: {row.label_state}",
                                      Patch(facecolor=colour, label=f"Label: {row.label_state}"))
            lax.set_xlim(0, 1)
            lax.set_xticks([0.5], ["label"], fontsize=7)
        if has_valid:
            vax = axes["valid"]
            for i, (kind, row) in enumerate(rows):
                if kind == "day" and row.is_valid_day is not None:
                    swatch = palette.DAY_VALIDITY[row.is_valid_day]
                    vax.add_patch(Rectangle((0, i), 1, 1, facecolor=swatch.colour, linewidth=0))
                    legend.setdefault(swatch.label, Patch(facecolor=swatch.colour, label=swatch.label))
            vax.set_xlim(0, 1)
            vax.set_xticks([0.5], ["valid"], fontsize=7)

        # The wear grid is narrower, so it is labelled every twelve hours, not six.
        for key, hours in (("activity", [0, 6, 12, 18, 24]), ("wear", [0, 12, 24])):
            axes[key].set_xlim(0, per_day)
            axes[key].set_xticks([h * per_day / 24 for h in hours], [f"{h:02d}:00" for h in hours])
        for key, a in axes.items():
            a.set_ylim(n_rows, 0)
            a.tick_params(axis="y", length=0)
            for side in ("left", "bottom", "top", "right"):
                a.spines[side].set_visible(False)
        ticks = [(i, v) for i, (k, v) in enumerate(rows) if k == "day"]
        every = max(1, len(ticks) // 24)
        first_axis = axes[cols[0]]
        first_axis.set_yticks([i + 0.5 for i, _ in ticks[::every]],
                              [f"{v.date:%a %d %b %Y}" for _, v in ticks[::every]], fontsize=7)
        axes["activity"].set_title(gram.label, loc="left", fontsize=9, color=palette.INK_SECONDARY)
        axes["wear"].set_title("Wear", loc="left", fontsize=9, color=palette.INK_SECONDARY)

        bar = fig.colorbar(image, ax=[axes["activity"]], location="bottom", shrink=0.6, aspect=40)
        bar.set_label(("log(1 + value) · " if gram.scale.log else "") + gram.scale.describe(), fontsize=8)
        bar.outline.set_visible(False)

        fig.suptitle(title or gram.participant_id, x=0.01, ha="left", fontsize=12, fontweight="bold")
        if legend:
            fig.legend(handles=list(legend.values()), loc="outside lower center",
                       ncols=min(len(legend), 5), frameon=False, fontsize=8)
    return fig


def _legend_patch_dotted(swatch: palette.Swatch) -> Patch:
    return Patch(facecolor=swatch.colour, hatch=swatch.hatch, edgecolor=palette.INK_MUTED,
                 linewidth=0, label=swatch.label)


# ---------------------------------------------------------------------------
# Recording: the coverage timeline
# ---------------------------------------------------------------------------


def coverage_figure_height(cov: coverage_view.Coverage) -> float:
    """The height :func:`coverage_figure` gives ``cov``, in inches."""
    return 0.55 * len(_coverage_lanes(cov)) + 1.6


def _coverage_lanes(cov: coverage_view.Coverage) -> list[str]:
    """The timeline's lanes, top to bottom: sessions only where the recording names them."""
    return ((["Sessions"] if cov.has_sessions else []) + ["Recorded days"]
            + (["Blocks"] if cov.blocks is not None else []))


def coverage_figure(
    cov: coverage_view.Coverage, *, width: float = 11.0, into=None, title: str | None = None,
    shown: tuple[pd.Timestamp, pd.Timestamp] | None = None,
) -> Figure:
    """Sessions, recorded days and (for a stated gap budget) coverage blocks.

    One calendar axis. A recorded day's bar is shaded by the share of its
    slots holding an epoch, so a partial first day reads as partial. The
    blocks lane appears only when ``cov.max_gap_days`` was given, and its
    title names the budget. ``shown`` (the first day and the day after the
    last) shades the dates the other views show (``palette.DATES_SHOWN``).
    """
    lanes = _coverage_lanes(cov)
    y = {name: len(lanes) - 1 - i for i, name in enumerate(lanes)}
    day = pd.Timedelta(days=1)
    cmap = LinearSegmentedColormap.from_list("riseup_sequential", palette.SEQUENTIAL)
    with rc_context(_rc()):
        fig = into if into is not None else Figure(
            figsize=(width, coverage_figure_height(cov)), layout="constrained"
        )
        ax = fig.subplots()
        if shown is not None:
            # Over the lanes, see-through, outlined: the recorded days under it stay readable.
            ax.axvspan(mdates.date2num(shown[0]), mdates.date2num(shown[1]),
                       facecolor=palette.DATES_SHOWN.colour, alpha=0.45,
                       edgecolor=palette.DATES_SHOWN.colour, linewidth=1.5, zorder=5)
        names = []
        for i, s in (cov.sessions.iterrows() if cov.has_sessions else ()):
            colour = palette.CATEGORICAL[i % 2 * 6]  # blue and violet alternate: neighbours differ
            _lane(ax, y["Sessions"], [(s["first_date"], s["last_date"] - s["first_date"] + day)], colour)
            if s["session_id"]:
                names.append((ax.text(mdates.date2num(s["first_date"]), y["Sessions"],
                                      f" {s['session_id']}", va="center", ha="left", fontsize=7,
                                      color=palette.GROUND),
                              s["first_date"], s["last_date"] + day))
        for date, share in zip(cov.days["date"], cov.days["share"]):
            _lane(ax, y["Recorded days"], [(date, day)], mcolors_to_hex(cmap(0.25 + 0.75 * float(share))))
        if cov.blocks is not None:
            for j, (_, b) in enumerate(cov.blocks.iterrows()):
                colour = palette.AXIS if j % 2 else palette.INK_MUTED
                _lane(ax, y["Blocks"], [(b["first_date"], b["last_date"] - b["first_date"] + day)], colour)
        ax.set_yticks(list(y.values()), [
            name if name != "Blocks" else coverage_view.stretches_lane(cov.max_gap_days) for name in y
        ], fontsize=8)
        ax.set_ylim(-0.6, len(lanes) - 0.4)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
        first = cov.days["date"].min()
        last = cov.days["date"].max() + day
        pad = (last - first) * 0.01
        ax.set_xlim(first - pad, last + pad)
        locator = mdates.AutoDateLocator()
        ax.xaxis.set_major_locator(locator)
        ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
        fig.suptitle(title or cov.participant_id, x=0.01, ha="left", fontsize=12, fontweight="bold")
        ax.set_title(
            coverage_view.summary_words(cov)
            + (" · yellow = the dates shown in the other views" if shown is not None else ""),
            loc="left", fontsize=9, color=palette.INK_SECONDARY,
        )
        if names:
            _fit_session_names(fig, ax, names)
    return fig


def _fit_session_names(fig, ax, names) -> None:
    """Keep a session's name inside its bar only where it fits; else set it beside the bar.

    Measured on the laid-out figure, not guessed from the number of characters:
    a name cut to "ses" names nothing. Beside means to the right of the bar, in
    ink, or to its left when the right would leave the axes.
    """
    from matplotlib.backends.backend_agg import FigureCanvasAgg

    root = fig.get_figure(root=True)  # a compared timeline is drawn into a subfigure
    # A bare Figure has no canvas that can measure text; Agg's is the one savefig uses.
    canvas = root.canvas if isinstance(root.canvas, FigureCanvasAgg) else FigureCanvasAgg(root)
    root.draw_without_rendering()
    renderer = canvas.get_renderer()
    right_edge = ax.get_window_extent(renderer).x1
    for text, first, end in names:
        bar = ax.transData.transform([(mdates.date2num(first), 0), (mdates.date2num(end), 0)])
        width = text.get_window_extent(renderer).width
        if width <= bar[1][0] - bar[0][0]:
            continue
        text.set_color(palette.INK)
        if bar[1][0] + width <= right_edge:
            text.set_x(mdates.date2num(end))
        else:
            text.set_x(mdates.date2num(first))
            text.set_text(f"{text.get_text().strip()} ")
            text.set_horizontalalignment("right")


# ---------------------------------------------------------------------------
# Recording: sleep per night
# ---------------------------------------------------------------------------

#: Height of one sleep-diary row in inches, and how a short stretch zooms in
#: (as :data:`ROW_FILL` does for the actigram).
NIGHT_ROW_HEIGHT: float = 0.24
NIGHT_ROW_FILL: float = 5.0
MAX_NIGHT_ROW_HEIGHT: float = 0.45

_FLAGGED = palette.NIGHT_QC[False]


def _clock_ticks(start_h: float, end_h: float, anchor_h: int) -> tuple[list[float], list[str]]:
    """Every six hours between two offsets from ``anchor_h`` o'clock, as clock times."""
    first = int(np.ceil(start_h / 6.0) * 6)
    ticks = list(range(first, int(end_h) + 1, 6))
    return [float(t) for t in ticks], [f"{(anchor_h + t) % 24:02d}:00" for t in ticks]


def _night_rows(view: sleep_view.Sleep) -> list[tuple[str, object]]:
    out: list[tuple[str, object]] = []
    for row in view.rows:
        if isinstance(row, actigram_view.GapRow):
            if row.collapsed:
                out.append(("divider", row))
            else:
                out.extend(("missing", row) for _ in range(row.n_days))
        else:
            out.append(("night", row))
    return out


def sleep_diary_height(view: sleep_view.Sleep) -> float:
    """The height :func:`sleep_diary_figure` gives ``view``, in inches."""
    n = max(len(_night_rows(view)), 1)
    row = _row_height(n, fill=NIGHT_ROW_FILL, least=NIGHT_ROW_HEIGHT, most=MAX_NIGHT_ROW_HEIGHT)
    return float(np.clip(row * n + 1.9, MIN_HEIGHT, MAX_HEIGHT))


def sleep_diary_columns(view: sleep_view.Sleep) -> tuple[bool, bool]:
    """Whether the diary draws a label strip and a "Why flagged" column: some night has a label, some is flagged."""
    rows = _night_rows(view)
    return (any(k == "night" and getattr(r, "label_state", None) for k, r in rows),
            any(k == "night" and getattr(r, "passed", None) is False for k, r in rows))


def sleep_diary_figure(
    view: sleep_view.Sleep, *, width: float = 11.0, title: str | None = None,
    hours: tuple[float, float] | None = None, into=None,
    columns: tuple[bool, bool] | None = None,
) -> Figure:
    """One row per night, a bar from falling asleep to waking, on a noon-to-noon clock.

    - A night that passed its checks is a solid bar; a flagged night is drawn
      in the failure colour, hatched, with its reason in words at the end of
      the row.
    - A recorded night with no sleep window says so in words, a night whose
      times the source did not report says that, and a recorded day whose
      night was not recorded (the recording stops before the next morning)
      says that instead.
    - Days not recorded are drawn by the actigram's gap rule, in its words
      and with its count: one divider that names the gap, or one shaded row
      per missing day.
    - Labels, where the dataset has them, are a strip on the left.

    ``hours`` fixes the clock range (a comparison shares one across people);
    ``columns`` fixes whether the label strip and the "Why flagged" column are
    drawn (:func:`sleep_diary_columns`), so the clocks of a comparison line up;
    ``into`` draws into a given sub-figure instead of a new figure.
    """
    rows = _night_rows(view)
    n = max(len(rows), 1)
    start_h, end_h = hours or view.axis_hours
    has_labels, has_flags = columns or sleep_diary_columns(view)
    legend: dict[str, Patch] = {}
    with rc_context(_rc()):
        fig = into if into is not None else Figure(
            figsize=(width, sleep_diary_height(view)), layout="constrained")
        cols = (["labels"] if has_labels else []) + ["nights"] + (["checks"] if has_flags else [])
        ratios = {"labels": 0.25, "nights": 10, "checks": 3.2}
        axes = dict(zip(cols, np.atleast_1d(fig.subplots(
            1, len(cols), sharey=True, width_ratios=[ratios[c] for c in cols]
        ))))
        ax, lax, cax = axes["nights"], axes.get("labels"), axes.get("checks")
        for i, (kind, row) in enumerate(rows):
            if kind == "night" and isinstance(row, sleep_view.NightRow):
                if row.onset is None:
                    ax.text((start_h + end_h) / 2, i + 0.5, "times not recorded by the device",
                            ha="center", va="center", fontsize=7, color=palette.INK_MUTED)
                    continue
                noon = row.date + pd.Timedelta(hours=12)
                a = (row.onset - noon) / pd.Timedelta(hours=1)
                b = (row.wake - noon) / pd.Timedelta(hours=1)
                flagged = row.passed is False
                ax.add_patch(Rectangle(
                    (a, i + 0.18), b - a, 0.64,
                    facecolor=_FLAGGED.colour if flagged else palette.SLEEP_EPISODE.colour,
                    hatch="//" if flagged else None, edgecolor=palette.GROUND if flagged else "none",
                    linewidth=0,
                ))
                if flagged:
                    cax.text(0.02, i + 0.5, row.words, ha="left", va="center",
                             fontsize=7, color=palette.INK_SECONDARY)
                    legend.setdefault("flagged", Patch(facecolor=_FLAGGED.colour, hatch="//",
                                                       edgecolor=palette.GROUND,
                                                       label="Night flagged by the checks"))
                else:
                    legend.setdefault("passed", Patch(facecolor=palette.SLEEP_EPISODE.colour,
                                                      label="Sleep window"))
            elif kind == "night":
                words = (sleep_view.ENDED_WORDS if isinstance(row, sleep_view.EndedRow)
                         else "no sleep window detected")
                ax.text((start_h + end_h) / 2, i + 0.5, words,
                        ha="center", va="center", fontsize=7, color=palette.INK_MUTED)
                ax.axhline(i + 0.5, color=palette.GRID, linewidth=0.6, linestyle=":", zorder=0)
            else:
                gap = row
                swatch = _GAP_SWATCH[gap.kind]
                ax.add_patch(Rectangle((start_h, i), end_h - start_h, 1,
                                       facecolor=swatch.colour, linewidth=0))
                if kind == "divider":
                    ax.axhline(i, color=palette.AXIS, linewidth=0.6)
                    ax.axhline(i + 1, color=palette.AXIS, linewidth=0.6)
                    # The actigram's own words and count: one hole, one size.
                    ax.text((start_h + end_h) / 2, i + 0.5, _gap_text(gap),
                            ha="center", va="center", fontsize=8, color=palette.INK_SECONDARY)
                else:
                    legend.setdefault(swatch.label, Patch(facecolor=swatch.colour, label=swatch.label))
            if lax is not None and kind == "night" and row.label_state:
                colours = palette.label_colours(list(view.label_states)) if view.label_states else {}
                colour = colours.get(row.label_state, palette.OTHER.colour)
                lax.add_patch(Rectangle((0, i), 1, 1, facecolor=colour, linewidth=0))
                legend.setdefault(f"label: {row.label_state}",
                                  Patch(facecolor=colour, label=f"Label: {row.label_state}"))

        ax.set_xlim(start_h, end_h)
        ticks, labels = _clock_ticks(start_h, end_h, 12)
        ax.set_xticks(ticks, labels)
        ax.xaxis.grid(True)
        ax.set_axisbelow(True)
        ax.set_ylim(n, 0)
        night_ticks = [(i, r) for i, (k, r) in enumerate(rows) if k == "night"]
        every = max(1, len(night_ticks) // 30)
        first = lax if lax is not None else ax
        first.set_yticks([i + 0.5 for i, _ in night_ticks[::every]],
                         [f"{r.date:%a %d %b %Y}" for _, r in night_ticks[::every]], fontsize=7)
        for a in (ax, lax):
            if a is None:
                continue
            a.tick_params(axis="y", length=0)
            for side in ("left", "top", "right"):
                a.spines[side].set_visible(False)
        if lax is not None:
            lax.set_xlim(0, 1)
            lax.set_xticks([0.5], ["label"], fontsize=7)
            lax.spines["bottom"].set_visible(False)
        if cax is not None:
            cax.set_xlim(0, 1)
            cax.set_xticks([])
            cax.tick_params(axis="y", length=0)
            for side in ("left", "top", "right", "bottom"):
                cax.spines[side].set_visible(False)
            cax.set_title("Why flagged", loc="left", fontsize=8, color=palette.INK_SECONDARY)
        fig.suptitle(title or view.participant_id, x=0.01, ha="left", fontsize=12, fontweight="bold")
        by = f" · detected by: {', '.join(view.devices)}" if view.devices else ""
        ax.set_title(f"Sleep windows, one row per night, noon to noon{by}", loc="left",
                     fontsize=9, color=palette.INK_SECONDARY)
        if legend:
            fig.legend(handles=list(legend.values()), loc="outside lower center",
                       ncols=min(len(legend), 5), frameon=False, fontsize=8)
    return fig


def _is_folded(axis: "actigram_view.FoldedAxis | None") -> bool:
    """Whether ``axis`` folds anything; an axis with no fold is drawn on the calendar as before."""
    return axis is not None and bool(axis.folds)


def _date_axis(ax, *, short: bool) -> None:
    """A calendar x axis; a few days must still read as days, not as hours of one day."""
    locator = mdates.DayLocator() if short else mdates.AutoDateLocator()
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))


def _draw_folds(axes, axis: "actigram_view.FoldedAxis", *, xlim: tuple[float, float],
                n_ticks: int = 8) -> None:
    """Mark each fold of ``axis`` on every panel, name it on the first, and date the stretches.

    A fold is two thin dashed edges, its gap's colour between them (nothing on an
    episodic root: no device was issued), and the actigram's words for it
    ("12 days: no device issued") at the top of the first panel. Ticks are
    dates, placed per stretch in proportion to its width, the year said where
    it changes.
    """
    from matplotlib.ticker import FixedLocator

    for fold in axis.folds:
        swatch = _GAP_SWATCH[fold.gap.kind]
        for ax in axes:
            ax.axvspan(fold.x0, fold.x1, facecolor=swatch.colour, edgecolor="none", zorder=0)
            for edge in (fold.x0, fold.x1):
                ax.axvline(edge, color=palette.AXIS, linewidth=0.8, linestyle=(0, (3, 2)), zorder=1)
        axes[0].text((fold.x0 + fold.x1) / 2, 0.97, _gap_text(fold.gap).replace(": ", ":\n", 1),
                     transform=axes[0].get_xaxis_transform(), ha="center", va="top", fontsize=6.5,
                     color=palette.INK_SECONDARY, zorder=3,
                     bbox=dict(facecolor=palette.GROUND, edgecolor="none", pad=1.0))

    day = pd.Timedelta(days=1)
    span = xlim[1] - xlim[0]
    positions: list[float] = []
    stamps: list[pd.Timestamp] = []
    for piece in axis.stretches:
        share = (piece.x1 - piece.x0) / span
        locator = mdates.AutoDateLocator(minticks=1, maxticks=max(2, round(n_ticks * share) + 1))
        candidates = [pd.Timestamp(mdates.num2date(v)).tz_localize(None)
                      for v in locator.tick_values(piece.start.to_pydatetime(),
                                                   (piece.end - day).to_pydatetime())]
        inside = [c for c in candidates if piece.start <= c < piece.end] or [piece.start]
        for stamp, x in zip(inside, axis.x(inside)):
            if not xlim[0] <= x <= xlim[1]:
                continue  # out of view: it must not use up the year's first label
            # Never two ticks closer than a fiftieth of the axis: labels would collide.
            if not positions or x - positions[-1] >= span / 50:
                positions.append(float(x))
                stamps.append(stamp)
    labels, year = [], None
    for stamp in stamps:
        labels.append(stamp.strftime("%d %b") if stamp.year == year else stamp.strftime("%d %b %Y"))
        year = stamp.year
    bottom = axes[-1]
    bottom.xaxis.set_major_locator(FixedLocator(positions))
    bottom.set_xticks(positions, labels, fontsize=8)
    bottom.set_xlim(*xlim)


def sleep_measures_height(series: list[sleep_view.MeasureSeries]) -> float:
    """The height :func:`sleep_measures_figure` gives ``series``, in inches."""
    return PANEL_HEIGHT * max(len(series), 1) + 1.2


def sleep_measures_figure(
    view: sleep_view.Sleep,
    series: list[sleep_view.MeasureSeries],
    *,
    recomputed: bool = False,
    width: float = 11.0,
    title: str | None = None,
    axis: "actigram_view.FoldedAxis | None" = None,
    ylims: dict[str, tuple[float, float]] | None = None,
    into=None,
) -> Figure:
    """One panel per measure, one point per night; flagged nights hollow.

    Nights are separate measurements, so points are not joined. With
    ``recomputed``, the value recomputed from the epoch sleep stages is drawn
    beside each night's, where it exists. On a folded ``axis``
    (``actigram.folded_axis``) the months between sessions take a narrow,
    named break instead of the width. ``ylims`` fixes a measure's value range
    (a comparison shares one across people); ``into`` draws into a given
    sub-figure instead of a new figure.
    """
    folded = _is_folded(axis)

    def at(dates):
        return axis.x(dates) if folded else dates

    n = max(len(series), 1)
    legend: dict[str, Line2D] = {}
    with rc_context(_rc()):
        fig = into if into is not None else Figure(
            figsize=(width, sleep_measures_height(series)), layout="constrained")
        axes = np.atleast_1d(fig.subplots(n, 1, sharex=True))
        for ax, s in zip(axes, series):
            ok = s.passed
            x = at(s.dates)
            ax.plot(x[ok], s.values[ok], linestyle="none", marker="o", markersize=4,
                    color=palette.SLEEP_EPISODE.colour)
            ax.plot(x[~ok], s.values[~ok], linestyle="none", marker="o", markersize=4,
                    markerfacecolor=palette.GROUND, markeredgecolor=_FLAGGED.colour)
            if ok.any():
                legend.setdefault("passed", Line2D([], [], linestyle="none", marker="o",
                                                   color=palette.SLEEP_EPISODE.colour,
                                                   label="Night passed the checks"))
            if (~ok).any():
                legend.setdefault("flagged", Line2D([], [], linestyle="none", marker="o",
                                                    markerfacecolor=palette.GROUND,
                                                    markeredgecolor=_FLAGGED.colour,
                                                    label="Night flagged"))
            if recomputed and s.epoch_values is not None:
                ax.plot(x, s.epoch_values, linestyle="none", marker="x", markersize=4,
                        color=palette.CATEGORICAL[2])
                legend.setdefault("epoch", Line2D([], [], linestyle="none", marker="x",
                                                  color=palette.CATEGORICAL[2],
                                                  label="Recomputed from the sleep stages"))
            if ylims and s.key in ylims:
                ax.set_ylim(*ylims[s.key])
            _panel_title(ax, s.label, subtitle="Per night" if ax is axes[0] else None)
            ax.yaxis.grid(True)
            ax.set_axisbelow(True)
        if series and len(series[0].dates):
            first, last = series[0].dates.min(), series[0].dates.max()
            if folded:
                low, high = axis.x([first, last])
                _draw_folds(axes, axis, xlim=(float(low) - 1, float(high) + 1))
            else:
                axes[-1].set_xlim(first - pd.Timedelta(days=1), last + pd.Timedelta(days=1))
                _date_axis(axes[-1], short=(last - first).days <= 14)
        fig.suptitle(title or view.participant_id, x=0.01, ha="left", fontsize=12, fontweight="bold")
        if legend:
            fig.legend(handles=list(legend.values()), loc="outside lower center",
                       ncols=min(len(legend), 4), frameon=False, fontsize=8)
    return fig


# ---------------------------------------------------------------------------
# Recording: window features
# ---------------------------------------------------------------------------


def _broken(x: pd.Series, y: np.ndarray, joined: np.ndarray) -> tuple[list, list]:
    """The points as one line broken wherever a window is not joined to the last."""
    xs: list = []
    ys: list = []
    for i, (xi, yi) in enumerate(zip(x, y)):
        if i and not joined[i]:
            xs.append(xi)
            ys.append(np.nan)
        xs.append(xi)
        ys.append(yi)
    return xs, ys


def _feature_lanes(view: features_view.FeatureWindows, labels: pd.DataFrame | None) -> list[str]:
    lanes = (["Circadian features"] if view.applicable else [])
    if labels is not None and len(labels):
        lanes.append("Label")
    return lanes


def feature_figure_height(
    view: features_view.FeatureWindows, panels: list[features_view.FeaturePanel],
    labels: pd.DataFrame | None = None,
) -> float:
    """The height :func:`feature_figure` gives ``view`` and ``panels``, in inches."""
    lanes = _feature_lanes(view, labels)
    return PANEL_HEIGHT * len(panels) + ((LANE_HEIGHT * len(lanes) + 0.2) if lanes else 0) + 1.3


def feature_figure(
    view: features_view.FeatureWindows,
    panels: list[features_view.FeaturePanel],
    *,
    labels: pd.DataFrame | None = None,
    label_states: tuple[str, ...] = (),
    width: float = 11.0,
    title: str | None = None,
    axis: "actigram_view.FoldedAxis | None" = None,
    ylims: dict[str, tuple[float, float]] | None = None,
    into=None,
) -> Figure:
    """One panel per feature over the windows, and the rhythm-check lane beneath.

    On a folded ``axis`` (``actigram.folded_axis``) the months between sessions
    take a narrow, named break instead of the width; lanes follow the same axis.

    - A point is one window at its middle; a line joins it to the previous
      window only when that window is one step earlier in the same stretch of
      recording, so a hole breaks the line. Clock-time features are points
      only, on a 00:00-24:00 axis.
    - A window with a clock change inside it is drawn hollow in every panel.
    - The **Circadian features** lane has one mark per window, coloured by the
      window's rhythm-check outcome (``palette.WINDOW_QC_REASON``). It is left
      out when the set did not ask the rhythm question at all.
    - The set's slug is in the title, so a saved figure says which
      configuration it shows.

    ``ylims`` fixes a feature's value range (a comparison shares one across
    people; a clock-time feature is always 00:00-24:00); ``into`` draws into a
    given sub-figure instead of a new figure.
    """
    w = view.windows
    lanes = _feature_lanes(view, labels)
    n = len(panels)
    heights = [PANEL_HEIGHT] * n + ([LANE_HEIGHT * len(lanes) + 0.2] if lanes else [])
    legend: dict[str, Patch | Line2D] = {}
    dst = w["dst"].to_numpy(dtype=bool)
    joined = w["joined"].to_numpy(dtype=bool)
    folded = _is_folded(axis)
    lane_axis = axis if folded else None
    mid_x = pd.Series(axis.x(w["mid"]), index=w.index) if folded else w["mid"]
    with rc_context(_rc()):
        fig = into if into is not None else Figure(
            figsize=(width, sum(heights) + 1.3), layout="constrained")
        axes = np.atleast_1d(fig.subplots(len(heights), 1, sharex=True, height_ratios=heights))
        for ax, panel in zip(axes[:n], panels):
            v = panel.values
            if not panel.clock:
                xs, ys = _broken(mid_x, v, joined)
                ax.plot(xs, ys, color=palette.CATEGORICAL[0], linewidth=0.8)
            ax.plot(mid_x[~dst], v[~dst], linestyle="none", marker="o", markersize=3.5,
                    color=palette.CATEGORICAL[0])
            if dst.any():
                ax.plot(mid_x[dst], v[dst], linestyle="none", marker="o", markersize=4,
                        markerfacecolor=palette.GROUND,
                        markeredgecolor=palette.STATUS["warning"])
                legend.setdefault("dst", Line2D([], [], linestyle="none", marker="o",
                                                markerfacecolor=palette.GROUND,
                                                markeredgecolor=palette.STATUS["warning"],
                                                label="Clock change inside the window"))
            if not panel.clock and ylims and panel.feature in ylims:
                ax.set_ylim(*ylims[panel.feature])
            if panel.clock:
                ax.set_ylim(0, 24)
                ax.set_yticks([0, 6, 12, 18, 24], ["00:00", "06:00", "12:00", "18:00", "24:00"])
            _panel_title(ax, panel.label,
                         subtitle=f"{view.slug} · {view.set_label}" if ax is axes[0] else None)
            ax.yaxis.grid(True)
            ax.set_axisbelow(True)
            if not np.isfinite(v).any():
                ax.text(0.5, 0.5, "no window has a value", transform=ax.transAxes,
                        ha="center", va="center", fontsize=8, color=palette.INK_MUTED)
        if lanes:
            strip = axes[n]
            y = {name: len(lanes) - 1 - i for i, name in enumerate(lanes)}
            if view.applicable:
                span = pd.Timedelta(days=max(1, min(view.step_days, view.length_days or 1)))
                for mid, lane in zip(w["mid"], w["lane"]):
                    swatch = (palette.WINDOW_QC_PASS if lane == features_view.LANE_PASS
                              else palette.WINDOW_QC_REASON[lane])
                    _lane(strip, y["Circadian features"], [(mid - span / 2, span)], swatch.colour,
                          axis=lane_axis)
                    legend.setdefault(swatch.label, Patch(facecolor=swatch.colour, label=swatch.label))
            if "Label" in y:
                colours = palette.label_colours(list(label_states)) if label_states else {}
                for start, end, state in zip(labels["start"], labels["end"], labels["state"]):
                    colour = colours.get(state, palette.OTHER.colour)
                    _lane(strip, y["Label"], [(start, end + pd.Timedelta(days=1) - start)], colour,
                          axis=lane_axis)
                    legend.setdefault(f"label: {state}", Patch(facecolor=colour, label=f"Label: {state}"))
            strip.set_yticks(list(y.values()), list(y.keys()), fontsize=8)
            strip.set_ylim(-0.6, len(lanes) - 0.4)
            strip.tick_params(axis="y", length=0)
            strip.spines["left"].set_visible(False)
        if folded and len(w):
            low, high = axis.x([w["window_start"].min(), w["window_end"].max()])
            pad = (high - low) * 0.01
            _draw_folds(axes, axis, xlim=(float(low - pad), float(high + pad)))
        else:
            if len(w):
                first, last = w["window_start"].min(), w["window_end"].max()
                pad = (last - first) * 0.01
                axes[-1].set_xlim(first - pad, last + pad)
            _date_axis(axes[-1], short=False)
        fig.suptitle(title or view.participant_id, x=0.01, ha="left", fontsize=12, fontweight="bold")
        if legend:
            fig.legend(handles=list(legend.values()), loc="outside lower center",
                       ncols=min(len(legend), 5), frameon=False, fontsize=8)
    return fig


# ---------------------------------------------------------------------------
# Cohort: one measure across people
# ---------------------------------------------------------------------------


def cohort_distribution(d: cohort_summary_view.Distribution, *, width: float = 8.0) -> Figure:
    """One dot per person, a box per group large enough for one, and each group's size, median and IQR beneath it.

    Dots are spread sideways by a fixed, seeded offset so a figure redraws the
    same. A group is boxed from ``cohort_summary.MIN_BOX_PEOPLE`` people
    (``cohort_summary.draws_box``) and its words are ``group_words``. The
    groups that are no value of the split ("Missing", "Differs between visits",
    a label file's "More than one state") are drawn as groups of their own, in
    grey (``Distribution.grey``), rather than dropped.
    """
    n = max(len(d.groups), 1)
    rng = np.random.default_rng(0)
    with rc_context(_rc()):
        fig = Figure(figsize=(max(width, 1.4 * n + 2), 4.2), layout="constrained")
        ax = fig.subplots()
        labels = []
        for i, (label, values) in enumerate(d.groups):
            grey = label in d.grey
            colour = palette.OTHER.colour if grey else palette.CATEGORICAL[0]
            if cohort_summary_view.draws_box(values):
                ax.boxplot([values], positions=[i], widths=0.5, showfliers=False,
                           medianprops={"color": palette.INK},
                           boxprops={"color": palette.INK_MUTED},
                           whiskerprops={"color": palette.INK_MUTED},
                           capprops={"color": palette.INK_MUTED})
            if len(values):
                ax.plot(i + rng.uniform(-0.18, 0.18, len(values)), values, linestyle="none",
                        marker="o", markersize=3, alpha=0.6, color=colour)
            labels.append(f"{label}\n{cohort_summary_view.group_words(values)}")
        ax.set_xticks(range(n), labels, fontsize=8)
        ax.set_xlim(-0.6, n - 0.4)
        ax.set_ylabel(d.label, fontsize=8)
        ax.yaxis.grid(True)
        ax.set_axisbelow(True)
        title = d.label + (f" by {d.group_column}" if d.group_column else "")
        fig.suptitle(title, x=0.01, ha="left", fontsize=12, fontweight="bold")
        ax.set_title(d.subtitle, loc="left", fontsize=9, color=palette.INK_SECONDARY)
    return fig


# ---------------------------------------------------------------------------
# Recording: comparisons (one figure, one sub-figure per slot)
# ---------------------------------------------------------------------------


def _slot_grid(heights: list[float], per_row: int, width: float) -> tuple[Figure, list]:
    """A figure with one sub-figure per slot, ``per_row`` to a row, each row as tall as its tallest.

    A last row with fewer slots keeps its empty cells, so every slot is the same width.
    """
    rows = [list(range(i, min(i + per_row, len(heights)))) for i in range(0, len(heights), per_row)]
    row_heights = [max(heights[i] for i in row) for row in rows]
    fig = Figure(figsize=(width, sum(row_heights)), layout="constrained")
    grid = fig.subfigures(len(rows), per_row, height_ratios=row_heights, squeeze=False)
    return fig, [grid[i // per_row][i % per_row] for i in range(len(heights))]


def compare_signal_figure(
    windows: list[signals_view.SignalWindow],
    titles: list[str],
    *,
    ylims: dict[str, tuple[float, float]],
    per_row: int = 1,
    width: float | None = None,
    **overlays: bool,
) -> Figure:
    """One Signal figure per slot, ``per_row`` to a row, each on its own dates and on shared value ranges."""
    heights = [signal_figure_height(w, **overlays) for w in windows]
    with rc_context(_rc()):
        fig, subs = _slot_grid(heights, per_row, width or (10.0 if per_row == 1 else 14.0))
        for sub, window, title in zip(subs, windows, titles):
            signal_figure(window, ylims=ylims, into=sub, title=title, **overlays)
    return fig


def compare_actigram_figure(
    grams: list[actigram_view.Actigram],
    titles: list[str],
    *,
    per_row: int = 1,
    width: float | None = None,
) -> Figure:
    """The actigrams, ``per_row`` to a row; the clock lines up across people either way."""
    heights = [actigram_figure_height(g) for g in grams]
    with rc_context(_rc()):
        fig, subs = _slot_grid(heights, per_row, width or (11.0 if per_row == 1 else 13.0))
        for sub, gram, title in zip(subs, grams, titles):
            actigram_figure(gram, into=sub, title=title)
    return fig


def compare_sleep_diary_figure(
    views: list[sleep_view.Sleep],
    titles: list[str],
    *,
    hours: tuple[float, float],
    per_row: int = 1,
    width: float | None = None,
) -> Figure:
    """The sleep diaries, ``per_row`` to a row, each on its own nights and on one shared clock range.

    Every diary draws the same columns, so the clocks line up from one to the next.
    """
    heights = [sleep_diary_height(v) for v in views]
    each = [sleep_diary_columns(v) for v in views]
    columns = (any(c[0] for c in each), any(c[1] for c in each))
    with rc_context(_rc()):
        fig, subs = _slot_grid(heights, per_row, width or (11.0 if per_row == 1 else 14.0))
        for sub, view, title in zip(subs, views, titles):
            sleep_diary_figure(view, into=sub, title=title, hours=hours, columns=columns)
    return fig


def compare_sleep_measures_figure(
    views: list[sleep_view.Sleep],
    series: list[list[sleep_view.MeasureSeries]],
    titles: list[str],
    *,
    ylims: dict[str, tuple[float, float]],
    axes: list["actigram_view.FoldedAxis | None"],
    recomputed: bool = False,
    per_row: int = 1,
    width: float | None = None,
) -> Figure:
    """The per-night measures, ``per_row`` to a row, each on its own nights and on shared value ranges."""
    heights = [sleep_measures_height(s) for s in series]
    with rc_context(_rc()):
        fig, subs = _slot_grid(heights, per_row, width or (11.0 if per_row == 1 else 14.0))
        for sub, view, s, title, axis in zip(subs, views, series, titles, axes):
            sleep_measures_figure(view, s, recomputed=recomputed, title=title, axis=axis,
                                  ylims=ylims, into=sub)
    return fig


def compare_feature_figure(
    views: list[features_view.FeatureWindows],
    panels: list[list[features_view.FeaturePanel]],
    titles: list[str],
    *,
    ylims: dict[str, tuple[float, float]],
    axes: list["actigram_view.FoldedAxis | None"],
    labels: list[pd.DataFrame | None],
    label_states: list[tuple[str, ...]],
    per_row: int = 1,
    width: float | None = None,
) -> Figure:
    """The window features, ``per_row`` to a row, each on its own windows and on shared value ranges."""
    heights = [feature_figure_height(v, p, lab) for v, p, lab in zip(views, panels, labels)]
    with rc_context(_rc()):
        fig, subs = _slot_grid(heights, per_row, width or (11.0 if per_row == 1 else 14.0))
        for sub, view, p, title, axis, lab, states in zip(subs, views, panels, titles, axes,
                                                          labels, label_states):
            feature_figure(view, p, labels=lab, label_states=states, title=title, axis=axis,
                           ylims=ylims, into=sub)
    return fig


def compare_coverage_figure(
    covs: list[coverage_view.Coverage], titles: list[str], *, width: float = 11.0,
    shown: list[tuple[pd.Timestamp, pd.Timestamp] | None] | None = None,
) -> Figure:
    """One coverage timeline per slot, stacked, each on its own calendar and with its own dates shaded."""
    heights = [coverage_figure_height(c) for c in covs]
    with rc_context(_rc()):
        fig = Figure(figsize=(width, sum(heights)), layout="constrained")
        subs = np.atleast_1d(fig.subfigures(len(covs), 1, height_ratios=heights))
        for sub, cov, title, dates in zip(subs, covs, titles, shown or [None] * len(covs)):
            coverage_figure(cov, into=sub, title=title, shown=dates)
    return fig


# ---------------------------------------------------------------------------
# Recording: the raw pane
# ---------------------------------------------------------------------------

#: Which columns of a modality's raw frame are drawn, and in which panel: one
#: entry per panel, because a panel is one unit (three acceleration axes
#: share one; temperature does not).
RAW_PANELS: dict[str, tuple[tuple[str, ...], ...]] = {
    "accelerometer": (("x", "y", "z"), ("temperature",)),
    "eda": (("eda",), ("temperature",)),
    "bvp": (("bvp",),),
}

#: What each raw panel's axis says, keyed by its first column.
RAW_AXIS_LABELS: dict[str, str] = {
    "x": "Acceleration (g)",
    "temperature": "Temperature (°C)",
    "eda": "EDA: skin conductance (µS)",
    "bvp": "Blood volume pulse (BVP)",
}

#: Height of one raw panel, and of the canonical panel beneath it, in inches.
RAW_PANEL_HEIGHT: float = 1.7
CANONICAL_PANEL_HEIGHT: float = 1.2


def raw_figure(
    frames: "raw_view.RawFrames",
    *,
    start: pd.Timestamp,
    end: pd.Timestamp,
    canonical: dict | None = None,
    width: float = 11.0,
) -> Figure:
    """Every raw sample of a window as density, with what preprocessing stored beneath it.

    One panel per modality and unit (``RAW_PANELS``): the three acceleration
    axes share a panel, temperature gets its own. Each series is rasterised by
    ``render/ds.py``, so nothing is thinned away and a recording hole stays a
    hole. Where ``canonical`` carries a
    ``views.raw.CanonicalWindow`` for a modality, the stored epochs are drawn
    under its panels as a step -- the comparison the pane exists for.
    """
    from riseup.viz.render import ds as ds_render

    canonical = canonical or {}
    # Panels in reading order: a modality's raw panels, then what preprocessing
    # stored for it, directly beneath. Temperature rides on more than one
    # modality's axis (E4 holds it on both ACC and EDA) and is drawn once.
    panels: list[tuple[str, str, list] | tuple[str, str, None]] = []
    heights: list[float] = []
    drawn_columns: set[str] = set()
    for modality, frame in frames.frames.items():
        for columns in RAW_PANELS.get(modality, tuple((c,) for c in frame.columns if c != "time")):
            present = [c for c in columns
                       if c in frame.columns and frame[c].notna().any()
                       and (c != "temperature" or "temperature" not in drawn_columns)]
            if not present:
                continue
            drawn_columns.update(present)
            panels.append((modality, RAW_AXIS_LABELS.get(present[0], present[0]), present))
            heights.append(RAW_PANEL_HEIGHT)
        if canonical.get(modality) is not None:
            panels.append((modality, "", None))
            heights.append(CANONICAL_PANEL_HEIGHT)
    if not heights:
        panels, heights = [(None, "", None)], [RAW_PANEL_HEIGHT]

    legend: dict[str, Line2D] = {}
    with rc_context(_rc()):
        fig = Figure(figsize=(width, sum(heights) + 1.2), layout="constrained")
        axes = np.atleast_1d(fig.subplots(len(heights), 1, sharex=True, height_ratios=heights))
        for ax, (modality, label, columns) in zip(axes, panels):
            if columns is None:
                if modality is None:
                    continue
                window = canonical[modality]
                ax.step(window.times, window.values, where="post",
                        color=palette.INK_SECONDARY, linewidth=0.9)
                if window.limits is not None:
                    low, high = window.limits
                    margin = (high - low) * 0.04  # a share of 0 or 1 sits clear of the frame
                    ax.set_ylim(low - margin, high + margin)
                _panel_title(ax, f"{window.label} · {_resolution(window.epoch_length_s)} epochs")
                legend.setdefault("stored", Line2D([], [], color=palette.INK_SECONDARY,
                                                   label="Stored in the canonical tables"))
            else:
                frame = frames.frames[modality]
                breaks = frames.breaks.get(modality)
                for i, column in enumerate(columns):
                    colour = palette.CATEGORICAL[i % len(palette.CATEGORICAL)]
                    raster = ds_render.rasterise(frame["time"], frame[column], colour=colour,
                                                 breaks=breaks)
                    if raster is None:
                        continue
                    ax.imshow(raster.image, extent=raster.extent, aspect="auto",
                              origin="lower", interpolation="nearest")
                    if len(columns) > 1:
                        legend.setdefault(column, Line2D([], [], color=colour, label=column))
                _panel_title(ax, label)
            ax.yaxis.grid(True)
            ax.set_axisbelow(True)

        axes[-1].set_xlim(start, end)
        locator = mdates.AutoDateLocator()
        axes[-1].xaxis.set_major_locator(locator)
        axes[-1].xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
        fig.suptitle(f"{frames.participant_id} · {frames.session_id}", x=0.01, ha="left",
                     fontsize=12, fontweight="bold")
        made_by = f" · {frames.source}" if frames.source else ""
        axes[0].set_title(
            f"{start:%d %b %Y %H:%M} to {end:%H:%M}{made_by} · every sample, drawn as density",
            loc="right", fontsize=8, color=palette.INK_SECONDARY,
        )
        if legend:
            fig.legend(handles=list(legend.values()), loc="outside lower center",
                       ncols=min(len(legend), 5), frameon=False, fontsize=8)
    return fig


# ---------------------------------------------------------------------------
# Results: a rung's curves, from the frames riseup.analysis.curves returns
# ---------------------------------------------------------------------------


def _square_axes(ax, xlabel: str, ylabel: str) -> None:
    ax.plot([0, 1], [0, 1], linestyle="--", linewidth=1, color=palette.INK_MUTED, zorder=1)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.set_aspect("equal")
    ax.set_xlabel(xlabel, fontsize=9)
    ax.set_ylabel(ylabel, fontsize=9)
    ax.grid(True, color=palette.GRID)
    ax.set_axisbelow(True)


def roc_figure(curve: pd.DataFrame, *, title: str, figsize: tuple[float, float] = (4.6, 4.6)) -> Figure:
    """A ROC curve per class (``analysis.curves.roc_curve``'s frame), against the diagonal a guess draws.

    The subtitle says how many rows each curve is drawn from, and how many
    of them are of the class.
    """
    with rc_context(_rc()):
        fig = Figure(figsize=figsize, layout="constrained")
        ax = fig.subplots()
        _square_axes(ax, "False alarms (false positive rate)", "Found (true positive rate)")
        counts = []
        for i, (cls, rows) in enumerate(curve.groupby("class", sort=False)):
            ax.step(rows["false_positive_rate"], rows["true_positive_rate"], where="post", linewidth=1.8,
                    color=palette.CATEGORICAL[i % len(palette.CATEGORICAL)], label=str(cls), zorder=2)
            counts.append(f"{cls}: {int(rows['n_positive'].iloc[0]):,} of {int(rows['n'].iloc[0]):,}")
        if curve["class"].nunique() > 1:
            ax.legend(fontsize=8, frameon=False, loc="lower right")
        fig.suptitle(title, x=0.01, ha="left", fontsize=11, fontweight="bold")
        ax.set_title("; ".join(counts) if counts else "no curve: one group only", loc="left", fontsize=8,
                     color=palette.INK_SECONDARY)
    return fig


def calibration_figure(curve: pd.DataFrame, *, title: str, units: str,
                       figsize: tuple[float, float] = (4.6, 4.6)) -> Figure:
    """A calibration curve (``analysis.curves.calibration_curve``'s frame): predicted against observed share.

    On the diagonal, a predicted 30 % comes true 30 % of the time. The subtitle counts the scored rows as ``units``
    (what one row is at the task's level, in the plural: ``viz.views.results.level_plural``).
    """
    with rc_context(_rc()):
        fig = Figure(figsize=figsize, layout="constrained")
        ax = fig.subplots()
        _square_axes(ax, "Predicted probability (bin mean)", "Observed share of the group")
        if len(curve):
            ax.plot(curve["mean_predicted"], curve["observed"], marker="o", markersize=4, linewidth=1.6,
                    color=palette.CATEGORICAL[0], zorder=2)
        fig.suptitle(title, x=0.01, ha="left", fontsize=11, fontweight="bold")
        ax.set_title(f"{int(curve['n'].iloc[0]):,} {units} in {len(curve)} bins" if len(curve) else
                     "no curve: one group only", loc="left", fontsize=8, color=palette.INK_SECONDARY)
    return fig


def predicted_observed_figure(pairs: pd.DataFrame, *, title: str, units: str,
                              figsize: tuple[float, float] = (4.6, 4.6)) -> Figure:
    """Each scored row's prediction against its observed value (``analysis.curves.predicted_observed``); the subtitle
    counts them as ``units`` (as :func:`calibration_figure`'s)."""
    with rc_context(_rc()):
        fig = Figure(figsize=figsize, layout="constrained")
        ax = fig.subplots()
        if len(pairs):
            low = float(min(pairs["observed"].min(), pairs["predicted"].min()))
            high = float(max(pairs["observed"].max(), pairs["predicted"].max()))
            pad = (high - low) * 0.05 or 1.0
            ax.plot([low - pad, high + pad], [low - pad, high + pad], linestyle="--", linewidth=1,
                    color=palette.INK_MUTED, zorder=1)
            ax.plot(pairs["observed"], pairs["predicted"], linestyle="none", marker="o", markersize=3.5,
                    alpha=0.7, color=palette.CATEGORICAL[0], zorder=2)
            ax.set_xlim(low - pad, high + pad)
            ax.set_ylim(low - pad, high + pad)
        ax.set_xlabel("Observed value", fontsize=9)
        ax.set_ylabel("Predicted value", fontsize=9)
        ax.grid(True, color=palette.GRID)
        ax.set_axisbelow(True)
        fig.suptitle(title, x=0.01, ha="left", fontsize=11, fontweight="bold")
        ax.set_title(f"{len(pairs):,} {units} scored", loc="left", fontsize=8, color=palette.INK_SECONDARY)
    return fig


def contingency_figure(table: pd.DataFrame, *, title: str, subtitle: str = "", width: float = 5.6) -> Figure:
    """A clustering's contingency table with a grouping (``analysis.clustering.contingency_table``'s frame).

    A row per cluster and a column per state (``mixed`` and ``unlabelled``
    last, where present); each cell shaded by its count on one sequential hue
    and labelled with the count itself, exactly: the shading guides the eye,
    the number is the reading.
    """
    values = table.to_numpy(dtype="float64") if table.size else np.zeros((0, 0))
    n_rows, n_cols = values.shape
    with rc_context(_rc()):
        fig = Figure(figsize=(max(width, 1.8 + 0.95 * n_cols), 1.5 + 0.42 * max(n_rows, 1)), layout="constrained")
        ax = fig.subplots()
        top = float(values.max()) if values.size else 0.0
        if values.size:
            cmap = LinearSegmentedColormap.from_list("riseup_sequential", list(palette.SEQUENTIAL))
            ax.imshow(values, aspect="auto", cmap=cmap, vmin=0.0, vmax=max(top, 1.0), interpolation="nearest")
            for i in range(n_rows):
                for j in range(n_cols):
                    dark = top > 0 and values[i, j] > 0.55 * top
                    ax.text(j, i, f"{int(values[i, j]):,}", ha="center", va="center", fontsize=9,
                            color=palette.GROUND if dark else palette.INK)
        else:
            ax.text(0.5, 0.5, "nothing to draw: no key was assigned", transform=ax.transAxes, ha="center",
                    va="center", fontsize=9, color=palette.INK_MUTED)
        labels = [str(c) for c in table.columns]
        ax.set_xticks(np.arange(n_cols), labels, fontsize=8, rotation=30 if max(map(len, labels), default=0) > 8
                      else 0, ha="right" if max(map(len, labels), default=0) > 8 else "center")
        # A cluster's index is named "cluster <j>"; a row already in words (the people split across clusters) as is.
        ax.set_yticks(np.arange(n_rows), [c if isinstance(c, str) else f"cluster {c}" for c in table.index],
                      fontsize=8)
        ax.set_xlabel("category of the label", fontsize=9)
        for side in ("top", "right", "left", "bottom"):
            ax.spines[side].set_visible(False)
        ax.tick_params(length=0)
        fig.suptitle(title, x=0.01, ha="left", fontsize=11, fontweight="bold")
        if subtitle:
            ax.set_title(subtitle, loc="left", fontsize=8, color=palette.INK_SECONDARY)
    return fig


# ---------------------------------------------------------------------------
# Study design: segmentation and windowing, on an example recording
# ---------------------------------------------------------------------------

#: The sketch's row names, top to bottom.
WINDOWING_ROWS: tuple[str, str, str] = ("Days recorded", "Stretches", "Windows")

#: What a window row's lanes may take in all, in rows' units: a long window at a short step stacks many lanes,
#: and they share this height rather than growing the figure.
_WINDOW_LANES_HEIGHT: float = 2.4


def windowing_example_figure(example: windowing_example_view.WindowingExample, *, width: float = 7.0) -> Figure:
    """The example recording in three rows: the days recorded, the stretches segmentation finds, the windows cut.

    One day is one column, numbered by its day of the month. A recorded day is the coverage timeline's full day
    (the darkest step of :data:`palette.SEQUENTIAL`), a day with no recording its gap (:data:`palette.GAP`); the
    stretches alternate the timeline's two greys, so two that meet still read as two; the windows are the first
    categorical hue, overlapping ones one under another (``example.windows["lane"]``), each set in by a sliver of
    ground so windows back to back read as separate. Where no window fits, the row says so. A two-entry legend
    names the days' two looks. No title: the page's caption says whose settings are drawn.
    """
    day = pd.Timedelta(1, "D")
    first = example.days["date"].min()
    n_days = len(example.days)

    def x(date) -> float:
        return float((pd.Timestamp(date) - first) / day)

    lane_step = min(0.8, _WINDOW_LANES_HEIGHT / example.n_lanes)
    rows_y = {"Days recorded": 0.0, "Stretches": -1.1}
    first_lane = -2.2
    windows_mid = first_lane - lane_step * (example.n_lanes - 1) / 2
    bottom = first_lane - lane_step * (example.n_lanes - 1) - 0.5
    height = 0.32 * (0.5 - bottom) + 0.75
    gap = 0.06  # of a day: the ground between two marks that touch
    with rc_context(_rc()):
        fig = Figure(figsize=(width, height), layout="constrained")
        ax = fig.subplots()
        for date, recorded in zip(example.days["date"], example.days["recorded"]):
            colour = palette.SEQUENTIAL[-1] if recorded else palette.GAP[None].colour
            ax.add_patch(Rectangle((x(date) + gap, rows_y["Days recorded"] - 0.35), 1 - 2 * gap, 0.7,
                                   facecolor=colour, edgecolor="none"))
        for j, (_, s) in enumerate(example.stretches.iterrows()):
            colour = palette.AXIS if j % 2 else palette.INK_MUTED
            ax.add_patch(Rectangle((x(s["first_date"]) + gap, rows_y["Stretches"] - 0.25),
                                   x(s["end"]) - x(s["first_date"]) - 2 * gap, 0.5,
                                   facecolor=colour, edgecolor="none"))
        bar = 0.7 * lane_step
        for _, w in example.windows.iterrows():
            y = first_lane - lane_step * int(w["lane"])
            ax.add_patch(Rectangle((x(w["window_start"]) + gap, y - bar / 2),
                                   x(w["window_end"]) - x(w["window_start"]) - 2 * gap, bar,
                                   facecolor=palette.CATEGORICAL[0], edgecolor="none"))
        if example.windows.empty:
            ax.text(0.2, first_lane, "No window fits", va="center", ha="left", fontsize=8,
                    color=palette.INK_SECONDARY)
        ax.set_xlim(0, n_days)
        ax.set_ylim(bottom, 0.5)
        ax.set_yticks([rows_y["Days recorded"], rows_y["Stretches"], windows_mid], list(WINDOWING_ROWS),
                      fontsize=8)
        ax.set_xticks([i + 0.5 for i in range(n_days)],
                      [str(d.day) for d in example.days["date"]], fontsize=7)
        ax.set_xlabel(first.strftime("%B"), fontsize=8, color=palette.INK_SECONDARY)
        ax.tick_params(axis="both", length=0)
        for side in ("left", "top", "right"):
            ax.spines[side].set_visible(False)
        ax.legend(handles=[Patch(facecolor=palette.SEQUENTIAL[-1], label="Recorded"),
                           Patch(facecolor=palette.GAP[None].colour, label=palette.GAP[None].label)],
                  loc="lower right", bbox_to_anchor=(1.0, 1.0), ncols=2, frameon=False, fontsize=7,
                  handlelength=1.0, borderaxespad=0.2)
    return fig


# ---------------------------------------------------------------------------
# Study design: how a split is used, on a made-up dataset
# ---------------------------------------------------------------------------

#: The ground between two folds, in squares: a fold reads as a block.
_FOLD_GAP: float = 0.6

#: A panel's rows above its people: its title and the folds' names, in rows' units.
_PANEL_HEAD: float = 1.5


def split_example_figure(example: split_example_view.SplitExample, *, width: float = 4.8) -> Figure:
    """Each design offered, one panel each, on the made-up people dealt into folds: who is in which set, row by row.

    A person is a square, the people grouped by fold with a gap between folds and each fold named above its squares
    (``split_use.fold_label``), but in a panel whose design deals nobody into folds (Describe,
    :func:`~riseup.viz.views.split_example.by_fold`), where they are spread evenly over the same width, unbroken and
    unnamed; a square's colour is the person's role in that row (:data:`palette.SPLIT_USE`: the
    training, model-selection and evaluation sets, or put in clusters), named once in a legend above the panels. Each
    panel is titled by the design's name (``split_use.DESIGN_WORDS``) and its rows by
    :attr:`~riseup.viz.views.split_example.SketchRow.label` (Nested cross-validation's ``Round 1`` to its kept model).
    Narrow by default, so it stays legible when a phone's screen scales it down. No caption: the page's says what
    is drawn.
    """
    xs: list[float] = []
    spans: dict[int, list[float]] = {}
    x, previous = 0.0, None
    for fold in example.folds:
        if previous is not None and fold != previous:
            x += _FOLD_GAP
        xs.append(x)
        spans.setdefault(fold, [x, x + 1])[1] = x + 1
        x, previous = x + 1, fold
    right = x
    heights = [len(rows) + _PANEL_HEAD for _, rows in example.panels] or [1.0]
    used = [r for r in split_example_view.ROLES
            if any(r in row.roles for _, rows in example.panels for row in rows)]
    # Inches per square, the axes taking most of the width; the height leaves room for each panel's title and the
    # padding between panels, so that every panel is as wide as the figure allows and their folds line up.
    unit = 0.82 * width / max(right, 1.0)
    with rc_context(_rc()):
        fig = Figure(figsize=(width, 0.5 + 1.1 * unit * sum(heights) + 0.25 * len(heights)), layout="constrained")
        axes = fig.subplots(len(heights), 1, gridspec_kw={"height_ratios": heights}, squeeze=False)[:, 0]
        even = [i * right / max(len(xs), 1) for i in range(len(xs))]
        for ax, (design, rows) in zip(axes, example.panels):
            folded = split_example_view.by_fold(design)
            for r, row in enumerate(rows):
                for left, role in zip(xs if folded else even, row.roles):
                    ax.add_patch(Rectangle((left + 0.08, -r - 0.42), 0.84, 0.84,
                                           facecolor=palette.SPLIT_USE[role], edgecolor="none"))
            for fold, (start, end) in (spans.items() if folded else ()):
                ax.text((start + end) / 2, 0.95, split_use_view.fold_label(fold), ha="center", va="center",
                        fontsize=7.5, color=palette.INK_SECONDARY)
            ax.set_xlim(0, right)
            ax.set_ylim(-len(rows) + 0.45, 1.45)
            ax.set_aspect("equal")  # a person is a square, in every panel alike
            ax.set_anchor("W")  # the panels' left edges stay together
            ax.set_yticks([-r for r in range(len(rows))], [row.label for row in rows], fontsize=8)
            ax.set_xticks([])
            ax.tick_params(axis="both", length=0)
            for side in ("left", "top", "right", "bottom"):
                ax.spines[side].set_visible(False)
            ax.set_title(split_use_view.DESIGN_WORDS[design], loc="left", fontsize=9, fontweight="bold")
        for ax in axes[len(example.panels):]:
            ax.set_axis_off()
        if used:
            fig.legend(handles=[Patch(facecolor=palette.SPLIT_USE[r], label=split_example_view.ROLE_WORDS[r])
                                for r in used],
                       loc="outside upper left", ncols=2 if len(used) > 3 else len(used), frameon=False,
                       fontsize=8, handlelength=1.0, columnspacing=1.2)
    return fig


def mcolors_to_hex(rgba) -> str:
    from matplotlib.colors import to_hex

    return to_hex(rgba)


def _resolution(epoch_length_s: int) -> str:
    return recording_view.resolution_label(epoch_length_s)


__all__ = [
    "CONFLICT_LABEL",
    "DRAWABLE_CLASSES",
    "FIGSIZE",
    "FONT_STACK",
    "MISSING_LABEL",
    "YEARLY_AFTER_YEARS",
    "can_draw",
    "count_line",
    "signal_figure",
    "actigram_figure",
    "coverage_figure",
    "raw_figure",
    "compare_actigram_figure",
    "compare_coverage_figure",
    "compare_signal_figure",
    "cohort_distribution",
    "feature_figure",
    "sleep_diary_figure",
    "sleep_measures_figure",
    "format_level",
    "column_distribution",
    "roc_figure",
    "calibration_figure",
    "predicted_observed_figure",
    "contingency_figure",
    "WINDOWING_ROWS",
    "windowing_example_figure",
    "split_example_figure",
]
