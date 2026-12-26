"""Draw one demo participant's week of hourly steps, its average day and the fitted cosinor.

Makes ``docs/user-guide/img/features-week.svg``, the figure of the page *Circadian and descriptive
features*, from the hourly ``epochs`` table of the study demo, so the figure is invented data and
can be rebuilt by anyone::

    python -m riseup.run.demo --data-root riseup-demo-study --kind longitudinal --participants 20
    python docs/scripts/features_figure.py riseup-demo-study

The week is the participant's first seven days, which is also their first window in the demo's
feature set ``E3600_L7_S1_steps``. Every recorded hour of it was worn, so the hourly values drawn
are the ones the windowing command computed its features from. The cosinor is drawn on the scale
it was fitted on, the logarithm of one plus the hourly steps (the ``log1p`` transform), never on
the steps themselves.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
# Text stays text, and the file is the same each time it is drawn.
matplotlib.rcParams.update({"svg.fonttype": "none", "svg.hashsalt": "riseup-docs"})
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from riseup.preprocessing import (  # noqa: E402
    compute_l5_m10,
    fit_cosinor_profile,
    fit_cosinor_series,
    read_canonical_tables,
)

PARTICIPANT = "demo-006"
#: The day after the week's last day: the participant's recording starts seven days before it.
WEEK_END = "2025-01-29"
OUTPUT = Path(__file__).resolve().parents[1] / "user-guide" / "img" / "features-week.svg"

STEPS = "#4C72B0"
CURVE = "#C44E52"
QUIET = "#8172B3"
ACTIVE = "#DD8452"
INK = "#333333"
MUTED = "#999999"
RULE = "#BBBBBB"


def _clock(hour: float) -> str:
    """A decimal hour as a clock time: 15.8 is 15:48."""
    minutes = int(round(hour * 60)) % (24 * 60)
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def _tidy(axis) -> None:
    axis.spines[["top", "right"]].set_visible(False)
    for side in ("left", "bottom"):
        axis.spines[side].set_color(RULE)
    axis.tick_params(color=RULE, labelcolor=INK)


def _shade_run(axis, onset: float, width: int, colour: str) -> None:
    """Shade a run of ``width`` hours starting at ``onset``, in two parts where it passes midnight."""
    end = onset + width
    for left, right in ((onset, min(end, 24)), (0, end - 24)):
        if right > left:
            axis.axvspan(left, right, color=colour, alpha=0.16, lw=0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("data_root", help="the study demo folder")
    args = parser.parse_args()

    epochs = read_canonical_tables(
        args.data_root, tables=["epochs"], epoch_length_s=3600, participant_ids=[PARTICIPANT], progress=False
    )["epochs"]
    week = epochs[epochs["timestamp"] < WEEK_END]
    week = week.assign(day=week["timestamp"].dt.date, hour=week["timestamp"].dt.hour)
    # The hourly matrix: a row for each day, a column for each hour of the day.
    table = week.pivot(index="day", columns="hour", values="steps").reindex(columns=range(24))
    hourly = table.to_numpy(dtype=float)
    days = list(table.index)
    n_days = len(days)

    average_day = np.nanmean(hourly, axis=0)
    spans = compute_l5_m10(average_day)
    logged = np.log1p(hourly)
    logged_average_day = np.nanmean(logged, axis=0)
    series_fit = fit_cosinor_series(logged)
    profile_fit = fit_cosinor_profile(logged_average_day)
    centres = np.arange(24) + 0.5

    fig = plt.figure(figsize=(10, 6.6))
    grid = fig.add_gridspec(2, 2, height_ratios=[1, 1.15], hspace=0.42, wspace=0.24)
    top = fig.add_subplot(grid[0, :])
    left = fig.add_subplot(grid[1, 0])
    right = fig.add_subplot(grid[1, 1])

    # The week, hour by hour: one bar per hour, a gap where an hour has no value.
    top.bar(np.arange(hourly.size) + 0.5, np.nan_to_num(hourly.ravel()), width=1.0, color=STEPS, lw=0)
    for day in range(1, n_days):
        top.axvline(day * 24, color=RULE, lw=0.8)
    top.set_xlim(0, n_days * 24)
    top.set_xticks(np.arange(n_days) * 24 + 12)
    top.set_xticklabels([f"{day:%a} {day.day} {day:%b}" for day in days])
    top.tick_params(axis="x", length=0)
    top.set_ylabel("steps in the hour")
    top.set_title(f"A week of hourly steps: an invented participant ({PARTICIPANT})", loc="left", fontsize=10)
    _tidy(top)

    # The average day, with the least active 5 hours and the most active 10 hours.
    _shade_run(left, spans.l5_onset, 5, QUIET)
    _shade_run(left, spans.m10_onset, 10, ACTIVE)
    left.bar(centres, average_day, width=0.9, color=STEPS, lw=0)
    height = float(np.nanmax(average_day))
    left.text(spans.l5_onset + 2.5, height * 1.04, f"L5: {spans.l5:.0f}\nfrom {_clock(spans.l5_onset)}",
              ha="center", va="bottom", fontsize=9, color=INK)
    left.text(spans.m10_onset + 5, height * 1.04, f"M10: {spans.m10:.0f}\nfrom {_clock(spans.m10_onset)}",
              ha="center", va="bottom", fontsize=9, color=INK)
    left.set_ylim(0, height * 1.3)
    left.set_xlim(0, 24)
    left.set_xticks(range(0, 25, 6))
    left.set_xticklabels([f"{hour:02d}:00" for hour in range(0, 25, 6)])
    left.set_xlabel("hour of the day")
    left.set_ylabel("steps in the hour,\nmean of the 7 days")
    left.set_title("The average day", loc="left", fontsize=10)
    _tidy(left)

    # The cosinor, on the scale it was fitted on.
    hours = np.tile(centres, n_days)
    right.plot(hours, logged.ravel(), linestyle="none", marker="o", markersize=3, color=MUTED, alpha=0.55,
               markeredgewidth=0, label="each hour of the week")
    right.plot(centres, logged_average_day, linestyle="none", marker="o", markersize=5, color=STEPS,
               markeredgecolor="white", markeredgewidth=0.8, label="the average day")
    clock = np.linspace(0, 24, 241)
    curve = series_fit.mesor + series_fit.amplitude * np.cos(2 * np.pi * (clock - series_fit.acrophase) / 24)
    right.plot(clock, curve, color=CURVE, lw=2, label="the fitted cosine")
    right.axhline(series_fit.mesor, color=CURVE, lw=0.9, linestyle=(0, (4, 3)))
    label = {"fontsize": 9, "color": INK, "bbox": {"facecolor": "white", "edgecolor": "none", "alpha": 0.85, "pad": 1.5}}
    right.text(0.3, series_fit.mesor + 0.15, f"MESOR {series_fit.mesor:.2f}", ha="left", va="bottom", **label)
    peak = series_fit.mesor + series_fit.amplitude
    right.annotate("", xy=(series_fit.acrophase, peak), xytext=(series_fit.acrophase, series_fit.mesor),
                   arrowprops={"arrowstyle": "<->", "color": INK, "lw": 1.0, "shrinkA": 0, "shrinkB": 0})
    right.text(series_fit.acrophase + 0.4, series_fit.mesor + series_fit.amplitude * 0.45,
               f"amplitude {series_fit.amplitude:.2f}", ha="left", va="center", **label)
    ceiling = max(peak, float(np.nanmax(logged)))
    right.plot([series_fit.acrophase] * 2, [peak, ceiling + 0.55], color=INK, lw=0.8, linestyle=(0, (1, 2)))
    right.text(series_fit.acrophase, ceiling + 0.6, f"acrophase {_clock(series_fit.acrophase)}",
               ha="center", va="bottom", **label)
    right.text(0.3, ceiling + 2.0,
               f"R² {series_fit.r2:.2f} over every hour, {profile_fit.r2:.2f} over the average day",
               ha="left", va="center", **label)
    right.set_ylim(bottom=min(0.0, float(curve.min())) - 0.3, top=ceiling + 2.6)
    right.set_xlim(0, 24)
    right.set_xticks(range(0, 25, 6))
    right.set_xticklabels([f"{hour:02d}:00" for hour in range(0, 25, 6)])
    right.set_xlabel("hour of the day")
    right.set_ylabel("log(1 + steps in the hour)")
    right.set_title("The cosinor, fitted to the transformed values", loc="left", fontsize=10)
    right.legend(loc="lower center", frameon=False, ncols=3, fontsize=8, handletextpad=0.3, columnspacing=1.0,
                 bbox_to_anchor=(0.5, -0.42))
    _tidy(right)

    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, metadata={"Date": None}, bbox_inches="tight")
    print(OUTPUT)


if __name__ == "__main__":
    main()
