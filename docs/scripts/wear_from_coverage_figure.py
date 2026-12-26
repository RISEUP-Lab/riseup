"""Draw three days of two demo participants for the consumer devices page: wear judged from coverage.

Makes ``docs/user-guide/img/wear-from-coverage.svg`` from the longitudinal demo, so the figure is
invented data and can be rebuilt by anyone::

    python -m riseup.run.demo --data-root riseup-demo-longitudinal --kind longitudinal --participants 4
    python docs/scripts/wear_from_coverage_figure.py riseup-demo-longitudinal
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
# Text stays text, and the file is the same each time it is drawn.
matplotlib.rcParams.update({"svg.fonttype": "none", "svg.hashsalt": "riseup-docs"})
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

from riseup.preprocessing import read_canonical_tables  # noqa: E402

#: A person whose wristband reports heart rate, and one whose wristband has no heart-rate sensor.
WITH_HEART_RATE = "demo-003"
WITHOUT_HEART_RATE = "demo-001"
FIRST_DAY = pd.Timestamp("2025-01-19")
DAYS = 3
END = FIRST_DAY + pd.Timedelta(DAYS, "D")
#: The demo's rule: an hour is worn when it holds at least this many minutes with a heart-rate reading.
THRESHOLD_MINUTES = 20
LABEL_AT = pd.Timestamp("2025-01-20 03:30")
OUTPUT = Path(__file__).resolve().parents[1] / "user-guide" / "img" / "wear-from-coverage.svg"

INK = "#333333"
NOT_WORN = "#BBBBBB"
UNKNOWN_EDGE = "#999999"
HOUR = pd.Timedelta(1, "h")
#: A bar a little narrower than its hour, so neighbouring hours stay apart.
BAR_WIDTH_DAYS = 0.8 / 24


def _hours(epochs: pd.DataFrame, participant: str) -> pd.DataFrame:
    """One participant's hourly rows over the days drawn."""
    one = epochs[epochs["participant_id"] == participant]
    inside = (one["timestamp"] >= FIRST_DAY) & (one["timestamp"] < END)
    return one[inside].sort_values("timestamp")


def _bars(axis, hours: pd.DataFrame, column: str) -> None:
    """One bar per hour, from the hour's start, for the rows that hold a value."""
    held = hours[hours[column].notna()]
    axis.bar(held["timestamp"], held[column].astype(float), width=BAR_WIDTH_DAYS, align="edge", color=INK, lw=0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("data_root", help="the longitudinal demo folder")
    args = parser.parse_args()

    tables = read_canonical_tables(args.data_root, tables=["epochs"], epoch_length_s=3600, progress=False)
    epochs = tables["epochs"]
    measured = _hours(epochs, WITH_HEART_RATE)
    unmeasured = _hours(epochs, WITHOUT_HEART_RATE)
    not_worn = measured.loc[measured["wear_flag"].eq(False).fillna(False), "timestamp"]
    if not unmeasured["wear_flag"].isna().all():
        raise SystemExit(f"{WITHOUT_HEART_RATE} has hours whose wear is known: draw another participant")

    fig, (coverage, steps, unknown) = plt.subplots(3, 1, figsize=(10, 6.2), sharex=True, height_ratios=[1.3, 1, 1])
    for axis in (coverage, steps):
        for start in not_worn:
            axis.axvspan(start, start + HOUR, color=NOT_WORN, alpha=0.6, lw=0)
    unknown.axvspan(FIRST_DAY, END, facecolor="none", edgecolor=UNKNOWN_EDGE,
                    hatch="///", lw=0, alpha=0.5)

    _bars(coverage, measured, "n_valid_minutes")
    coverage.axhline(THRESHOLD_MINUTES, color=INK, lw=0.8, ls="--")
    # The label sits over the night the band was off the wrist, where no bar is in its way.
    coverage.annotate(f"worn from\n{THRESHOLD_MINUTES} minutes", xy=(LABEL_AT, THRESHOLD_MINUTES), xytext=(0, 3),
                      textcoords="offset points", ha="center", va="bottom", fontsize=9, color=INK)
    coverage.set_ylim(0, 60)
    coverage.set_yticks([0, 20, 40, 60])
    coverage.set_ylabel("minutes with a\nheart-rate reading")
    _bars(steps, measured, "steps")
    steps.set_ylabel("steps")
    _bars(unknown, unmeasured, "steps")
    unknown.set_ylabel("steps")

    unknown.set_xlim(FIRST_DAY, END)
    unknown.xaxis.set_major_locator(mdates.HourLocator(byhour=[0, 12]))
    unknown.xaxis.set_major_formatter(mdates.DateFormatter("%a %H:%M"))
    for axis in (coverage, steps, unknown):
        axis.spines[["top", "right"]].set_visible(False)

    handles = [
        plt.Rectangle((0, 0), 1, 1, color=NOT_WORN, alpha=0.6),
        plt.Rectangle((0, 0), 1, 1, facecolor="none", edgecolor=UNKNOWN_EDGE, hatch="///", lw=0, alpha=0.5),
    ]
    fig.legend(handles, ["not worn", "wear unknown"], loc="upper right", frameon=False, ncols=2,
               bbox_to_anchor=(0.985, 1.0))
    coverage.set_title(f"A wristband that reports heart rate ({WITH_HEART_RATE}), one row per hour",
                       loc="left", fontsize=10)
    unknown.set_title(f"A wristband with no heart-rate sensor ({WITHOUT_HEART_RATE}), the same three days",
                      loc="left", fontsize=10)
    fig.tight_layout()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, metadata={"Date": None})
    print(OUTPUT)


if __name__ == "__main__":
    main()
