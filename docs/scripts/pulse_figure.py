"""Draw ten seconds of one demo participant's pulse wave, with its beats, for the pulse page.

Makes ``docs/user-guide/img/pulse.svg`` from a raw pulse file of the E4 sessions demo, so the
figure is invented data and can be rebuilt by anyone::

    python -m riseup.run.demo --data-root riseup-demo-sessions --kind sessions --participants 4
    python docs/scripts/pulse_figure.py riseup-demo-sessions

The beats are found on thirty minutes of signal, starting five hours into the recording (1 am,
asleep), and ten seconds of them are drawn.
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

from riseup.preprocessing.sensors import bvp  # noqa: E402

PARTICIPANT = "sub-demo-001"
SESSION = "ses-01"
OUTPUT = Path(__file__).resolve().parents[1] / "user-guide" / "img" / "pulse.svg"

#: Where the stretch starts, in hours from the start of the recording (1 am, asleep), how many
#: minutes the beats are found on, and which seconds of them are drawn.
START_HOURS = 5
MINUTES = 30
DRAWN_S = (60.0, 70.0)

WAVE = "#4C72B0"
BEAT = "#C44E52"
INK = "#333333"
RULE = "#BBBBBB"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("data_root", help="the E4 sessions demo folder")
    args = parser.parse_args()

    path = Path(args.data_root) / "sourcedata" / PARTICIPANT / SESSION / "wearable" / "bvp.csv"
    # An E4 file: the start time, the sampling rate, then one sample per row.
    _, fs = np.loadtxt(path, max_rows=2)
    skip = int(START_HOURS * 3600 * fs)
    wave = np.loadtxt(path, skiprows=2 + skip, max_rows=int(MINUTES * 60 * fs))
    beats = bvp.detect_beats(wave, fs=fs)

    seconds = np.arange(wave.size) / fs
    shown = (seconds >= DRAWN_S[0]) & (seconds <= DRAWN_S[1])
    peaks = beats["peak_index"]
    peaks = peaks[(seconds[peaks] >= DRAWN_S[0]) & (seconds[peaks] <= DRAWN_S[1])]

    fig, axis = plt.subplots(figsize=(10, 3.4))
    axis.plot(seconds[shown] - DRAWN_S[0], wave[shown], color=WAVE, lw=1.5,
              solid_joinstyle="round", label="pulse wave, as recorded")
    axis.plot(seconds[peaks] - DRAWN_S[0], wave[peaks], linestyle="none", marker="o", markersize=7,
              color=BEAT, markeredgecolor="white", markeredgewidth=1.5, label="beats found")

    # One beat interval, between the fourth and fifth beats drawn, and the rate it gives.
    first, second = seconds[peaks[3]] - DRAWN_S[0], seconds[peaks[4]] - DRAWN_S[0]
    interval = second - first
    height = wave[shown].max() * 1.22
    axis.annotate("", xy=(first, height), xytext=(second, height),
                  arrowprops={"arrowstyle": "<->", "color": INK, "lw": 1.0, "shrinkA": 0, "shrinkB": 0})
    axis.text((first + second) / 2, height * 1.06,
              f"one beat interval: {interval:.2f} s, a rate of {60 / interval:.0f} beats a minute",
              ha="center", va="bottom", fontsize=9, color=INK)

    axis.set_xlim(0, DRAWN_S[1] - DRAWN_S[0])
    axis.set_ylim(top=height * 1.38)
    axis.set_xlabel("seconds")
    axis.set_ylabel("blood volume pulse\n(arbitrary units)")
    axis.spines[["top", "right"]].set_visible(False)
    for side in ("left", "bottom"):
        axis.spines[side].set_color(RULE)
    axis.tick_params(color=RULE, labelcolor=INK)
    axis.legend(loc="lower right", frameon=False, ncols=2, bbox_to_anchor=(1.0, 1.0), borderaxespad=0.2)
    axis.set_title(f"An invented participant's pulse wave, asleep ({PARTICIPANT})", loc="left", fontsize=10)
    fig.tight_layout()
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT, metadata={"Date": None})
    print(OUTPUT)


if __name__ == "__main__":
    main()
