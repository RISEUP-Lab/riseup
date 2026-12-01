"""Datashader rasterisation: many samples to one image, so nothing is thinned away.

A day of raw accelerometry is ~8.6 M points per axis. Drawn as a line that is
either unreadably slow or quietly decimated -- and a decimated raw trace is the
one thing this pane exists to avoid, since it is the view a reader uses to
judge whether the canonical tables are right. Datashader aggregates every
sample into a fixed grid instead: measured, 8.6 M points rasterise in 1.7 s to
a 1200x300 image of 1.4 MB.

**It returns an array, never a figure.** ``render/mpl.py`` draws the raster on
a time axis with ``imshow``, so a raw panel saves, prints and carries a
sidecar exactly like every other figure in the package.

Imported lazily by its callers: Datashader ships in the ``riseup[viz]`` extra,
and ``riseup.viz`` must stay importable without it.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd

#: The raster's size in pixels. Wider than any panel is drawn, so the image is
#: downscaled rather than stretched; taller than a panel for the same reason.
WIDTH: int = 1400
HEIGHT: int = 320


@dataclasses.dataclass(frozen=True)
class Raster:
    """One rasterised series, with the extent it covers.

    ``image`` is ``(height, width, 4)`` RGBA, **row 0 at the bottom of the value
    range** (``y0``), so it is drawn with ``imshow(..., extent=extent,
    origin="lower")``. ``extent`` is ``(x0, x1, y0, y1)`` in matplotlib date
    numbers and data units.
    """

    image: np.ndarray
    extent: tuple[float, float, float, float]
    n_points: int
    colour: str


def rasterise(
    time: pd.Series,
    values: pd.Series,
    *,
    colour: str,
    breaks: list[int] | None = None,
    width: int = WIDTH,
    height: int = HEIGHT,
    y_range: tuple[float, float] | None = None,
) -> Raster | None:
    """Rasterise one series; ``None`` when it holds no finite value.

    Parameters
    ----------
    time : pandas.Series of datetime64
    values : pandas.Series
    colour : str
        The line's colour, from ``riseup.viz.palette``.
    breaks : list of int, optional
        Sample positions after which the axis is discontinuous
        (``timebase.find_breaks``). The series is split there, so a recording
        hole is never drawn joined.
    y_range : tuple, optional
        The value range to rasterise over. Defaults to the data's own.
    """
    import datashader as ds
    import datashader.transfer_functions as tf
    from matplotlib import dates as mdates

    frame = pd.DataFrame({"x": pd.to_datetime(time).to_numpy(),
                          "y": np.asarray(values, dtype="float64")})
    finite = np.isfinite(frame["y"].to_numpy())
    if not finite.any():
        return None
    # A break is a hole in the recording: a null row between the two sides
    # stops Datashader joining across it (it breaks a line at NaN), the same
    # rule the epoch views apply. Inserted before anything is dropped, because
    # the break positions are positions in this frame.
    if breaks:
        frame = _split_at(frame, breaks)
    x = frame["x"].astype("int64").to_numpy()
    values_only = frame["y"].to_numpy()
    lo, hi = (y_range if y_range is not None
              else (float(np.nanmin(values_only)), float(np.nanmax(values_only))))
    if hi <= lo:
        hi = lo + 1e-9
    canvas = ds.Canvas(plot_width=int(width), plot_height=int(height),
                       x_range=(float(x.min()), float(x.max())), y_range=(lo, hi))
    aggregated = canvas.line(frame.assign(x=x), "x", "y")
    # A picture's first row is its top; the Raster's is the bottom of the value
    # range, as matplotlib's origin="lower" reads it. Without the flip every
    # panel is drawn upside down: low skin conductance reads as high.
    image = np.flipud(np.asarray(tf.shade(aggregated, cmap=[colour]).to_pil()))
    extent = (
        mdates.date2num(pd.Timestamp(x.min())),
        mdates.date2num(pd.Timestamp(x.max())),
        lo,
        hi,
    )
    return Raster(image=image, extent=extent, n_points=int(frame["y"].notna().sum()),
                  colour=colour)


def _split_at(frame: pd.DataFrame, breaks: list[int]) -> pd.DataFrame:
    """Insert a null row after each break, so the raster shows the hole."""
    positions = sorted({int(i) for i in breaks if 0 <= int(i) < len(frame) - 1})
    if not positions:
        return frame
    pieces = []
    previous = 0
    for position in positions:
        pieces.append(frame.iloc[previous:position + 1])
        gap = frame.iloc[position:position + 1].copy()
        gap["y"] = np.nan
        pieces.append(gap)
        previous = position + 1
    pieces.append(frame.iloc[previous:])
    return pd.concat(pieces, ignore_index=True)


__all__ = ["HEIGHT", "Raster", "WIDTH", "rasterise"]
