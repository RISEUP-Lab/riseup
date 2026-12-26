"""Draw one demo participant's recording for the preprocessing page.

Makes ``docs/user-guide/img/demo-recording.svg`` from the E4 sessions demo, so the figure is
invented data and can be rebuilt by anyone::

    python -m riseup.run.demo --data-root riseup-demo-sessions --kind sessions --participants 4
    python -m riseup.run.e4 --data-root riseup-demo-sessions --sensors accelerometer
    python docs/scripts/demo_recording_figure.py riseup-demo-sessions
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

PARTICIPANT = "sub-demo-001"
OUTPUT = Path(__file__).resolve().parents[1] / "user-guide" / "img" / "demo-recording.svg"

ASLEEP = "#4C72B0"
NOT_WORN = "#BBBBBB"


def _spans(timestamps: pd.Series, mask: pd.Series, epoch: pd.Timedelta) -> list[tuple]:
    """Start and end of each run of consecutive epochs where ``mask`` holds."""
    spans, start, previous = [], None, None
    for time, on in zip(timestamps, mask, strict=True):
        if on and start is None:
            start = time
        if not on and start is not None:
            spans.append((start, previous + epoch))
            start = None
        previous = time
    if start is not None:
        spans.append((start, previous + epoch))
    return spans


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("data_root", help="the processed E4 sessions demo folder")
    args = parser.parse_args()

    tables = read_canonical_tables(args.data_root, tables=["epochs"], epoch_length_s=60, progress=False)
    epochs = tables["epochs"]
    one = epochs[epochs["participant_id"] == PARTICIPANT].sort_values("timestamp")
    epoch = pd.Timedelta(60, "s")
    asleep = _spans(one["timestamp"], one["sleep_stage"].eq("asleep").fillna(False), epoch)
    not_worn = _spans(one["timestamp"], ~one["wear_flag"].fillna(False).astype(bool), epoch)

    fig, (top, bottom) = plt.subplots(2, 1, figsize=(10, 4.6), sharex=True, height_ratios=[2, 1])
    for axis in (top, bottom):
        for start, end in asleep:
            axis.axvspan(start, end, color=ASLEEP, alpha=0.15, lw=0)
        for start, end in not_worn:
            axis.axvspan(start, end, color=NOT_WORN, alpha=0.6, lw=0)
    top.plot(one["timestamp"], one["enmo"] * 1000, color="black", lw=0.6)
    top.set_ylabel("movement, ENMO (mg)")
    bottom.plot(one["timestamp"], one["temp_avg"], color="#C44E52", lw=0.8)
    bottom.set_ylabel("skin temp. (°C)")
    bottom.xaxis.set_major_locator(mdates.HourLocator(byhour=[0, 6, 12, 18]))
    bottom.xaxis.set_major_formatter(mdates.DateFormatter("%a %H:%M"))
    for axis in (top, bottom):
        axis.spines[["top", "right"]].set_visible(False)
    handles = [
        plt.Rectangle((0, 0), 1, 1, color=ASLEEP, alpha=0.15),
        plt.Rectangle((0, 0), 1, 1, color=NOT_WORN, alpha=0.6),
    ]
    top.legend(handles, ["asleep", "not worn"], loc="upper right", frameon=False, ncols=2)
    top.set_title(f"One invented participant's E4 recording, one row per minute ({PARTICIPANT})",
                  loc="left", fontsize=10)
    fig.tight_layout()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, metadata={"Date": None})
    print(OUTPUT)


if __name__ == "__main__":
    main()
