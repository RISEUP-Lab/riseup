"""The actigram: one row per day, clock time across, one channel as colour.

**Built on the dense array the models read**. The recording's
coverage blocks are laid out by ``windowing/dense.plan_dense_layout`` and
filled by ``dense.hydrate_epochs``, so every day is exactly
``86400 / epoch_length_s`` slots and an epoch that does not exist is a masked
slot -- a partial first day shows its *padding*, drawn as padding. The same
array, drawn the same way, is what a later "what the model sees" view shows.

**Gaps are drawn by what the dataset declares**. Blocks
are cut at every missing day (a gap budget of 0 -- the actigram draws every
recorded day whatever budget a model uses), and between two blocks:

- on an **episodic** root, a gap between two sessions is the study calendar
  -- *no device issued* -- and collapses to one divider row;
- a gap inside one session, or any gap on a **continuous** root, is a hole in
  a person's record -- *no data recorded* -- and keeps one empty row per day,
  because it may be the signal; past :data:`GAP_COLLAPSE_DAYS` it too
  collapses to a divider that says how many days are missing;
- on an **undeclared** root, a gap is *no data*, and follows the continuous
  rule.

**The same rule folds a time axis** (:func:`folded_axis`): a figure with one
point per night or per window, drawn on calendar time, would spend most of its
width on months between an episodic study's sessions. A gap the actigram collapses is folded
there to a narrow, named break; every other hole keeps its true width.

**Wear is its own grid** beside the channel's, because colour already carries
activity and the two cannot share a cell without one hiding the other.
"""

from __future__ import annotations

import dataclasses
import typing as t

import numpy as np
import pandas as pd

from riseup.preprocessing.windowing import classical
from riseup.preprocessing.windowing import dense
from riseup.preprocessing.windowing import segments
from riseup.viz.views import recording as recording_view
from riseup.viz.views.recording import NO_EPOCH, NOT_WORN, WEAR_UNKNOWN, WORN

#: A run of missing days longer than this collapses to one divider row, even
#: where missing days are otherwise drawn as empty rows. A display choice.
GAP_COLLAPSE_DAYS: int = 30

#: Kinds of gap, and the palette entry each is drawn with.
GAP_NO_DEVICE = "no_device"  # episodic, between sessions: palette.GAP["episodic"]
GAP_NO_DATA = "no_data"  # a hole in a record: palette.GAP["continuous"]
GAP_UNDECLARED = "undeclared"  # the root declares no regime: palette.GAP[None]

#: The colour scale's percentile clip. One spike must not wash out the rest.
SCALE_PERCENTILE: float = 99.0

#: Fixed scales, per channel, for comparing two people on one scale. Display
#: choices. Count-like channels are given per minute and scaled by the epoch
#: length (see :func:`fixed_scale`), so the same bound means the same thing at
#: every resolution.
FIXED_SCALES: dict[str, tuple[float, float]] = {
    "enmo": (0.0, 0.3),
    "mad": (0.0, 0.3),
    "steps": (0.0, 150.0),  # per minute
    "hr_avg": (40.0, 160.0),
    "temp_avg": (20.0, 40.0),
    "eda_scl_mean": (0.0, 20.0),
    "eda_scr_count": (0.0, 5.0),  # per minute
    "eda_scr_amplitude_sum": (0.0, 5.0),  # per minute
    "eda_valid_fraction": (0.0, 1.0),
    "bvp_quality_mean": (0.0, 1.0),
    "n_valid_minutes": (0.0, 60.0),
}

SCALE_PERCENTILE_KIND = "percentile"
SCALE_FIXED_KIND = "fixed"


@dataclasses.dataclass(frozen=True)
class Scale:
    """How values became colours: recorded on the figure and in the sidecar."""

    kind: str
    vmin: float
    vmax: float
    log: bool

    def describe(self) -> str:
        how = (
            f"clipped at this person's {SCALE_PERCENTILE:g}th percentile"
            if self.kind == SCALE_PERCENTILE_KIND
            else "fixed for this channel"
        )
        return f"{_number(self.vmin)} to {_number(self.vmax)}, {how}" + (", log scale" if self.log else "")


def _number(value: float) -> str:
    """A scale bound as a reader writes it: ``9000.0`` -> ``"9,000"``, ``0.3`` -> ``"0.3"``."""
    return f"{value:,.0f}" if abs(value) >= 100 else f"{value:.3g}"


@dataclasses.dataclass(frozen=True)
class DayRow:
    """One calendar day of the grid.

    ``values`` is ``NaN`` wherever there is no value; ``wear`` holds the wear
    codes (``recording.WORN`` and its three companions), ``NO_EPOCH`` where the
    slot is padding.
    """

    date: pd.Timestamp
    values: np.ndarray
    wear: np.ndarray
    is_valid_day: bool | None
    label_state: str | None


@dataclasses.dataclass(frozen=True)
class GapRow:
    """Missing days between two blocks: ``n_days`` rows, or one divider when collapsed."""

    first_date: pd.Timestamp
    n_days: int
    kind: str
    collapsed: bool


@dataclasses.dataclass(frozen=True)
class SleepMark:
    """A sleep episode's part within one day row, as fractions of the day."""

    date: pd.Timestamp
    start: float
    stop: float


@dataclasses.dataclass(frozen=True)
class Actigram:
    """What the actigram draws, top row first."""

    participant_id: str
    channel: str
    label: str
    epoch_length_s: int
    epochs_per_day: int
    rows: list[DayRow | GapRow]
    sleep: list[SleepMark]
    scale: Scale
    label_states: tuple[str, ...]
    deployment_regime: str | None

    @property
    def day_rows(self) -> list[DayRow]:
        return [r for r in self.rows if isinstance(r, DayRow)]


def fixed_scale(channel: str, epoch_length_s: int) -> tuple[float, float]:
    """The fixed bounds for ``channel`` at this resolution."""
    lo, hi = FIXED_SCALES.get(channel, (0.0, 1.0))
    per_minute = channel in classical.COUNT_LIKE_SIGNALS or channel in (
        "eda_scr_count", "eda_scr_amplitude_sum"
    )
    factor = epoch_length_s / 60 if per_minute else 1.0
    return lo * factor, hi * factor


def _scale(values: np.ndarray, channel: str, epoch_length_s: int, *, kind: str, log: bool) -> Scale:
    if kind == SCALE_FIXED_KIND:
        vmin, vmax = fixed_scale(channel, epoch_length_s)
    elif kind == SCALE_PERCENTILE_KIND:
        present = values[~np.isnan(values)]
        vmin = float(np.nanmin(present)) if present.size else 0.0
        vmax = float(np.percentile(present, SCALE_PERCENTILE)) if present.size else 1.0
        if vmax <= vmin:
            vmax = vmin + 1.0
    else:
        raise ValueError(f"scale must be {SCALE_PERCENTILE_KIND!r} or {SCALE_FIXED_KIND!r}, got {kind!r}.")
    return Scale(kind=kind, vmin=vmin, vmax=vmax, log=log)


def actigram(
    rec: recording_view.Recording,
    channel: str,
    *,
    scale: str = SCALE_PERCENTILE_KIND,
    log: bool = False,
) -> Actigram:
    """Lay a recording out as an actigram of one channel.

    Parameters
    ----------
    rec : Recording
    channel : str
        One of ``rec.channels``.
    scale : {"percentile", "fixed"}, default "percentile"
        How values map to colours; a display choice, recorded on the result.
    log : bool, default False
        Colour by ``log1p`` of the value -- for a heavily skewed channel.
    """
    if channel not in rec.channels:
        raise ValueError(f"{channel} has no values for {rec.participant_id}.")

    epochs = rec.epochs.copy()
    epochs["_wear"] = np.where(
        epochs["wear_flag"].isna(),
        WEAR_UNKNOWN,
        np.where(epochs["wear_flag"].fillna(False).astype(bool), WORN, NOT_WORN),
    ).astype("float64")
    days = segments.recorded_days_from_epochs(epochs)
    blocks = segments.find_coverage_blocks(
        days, max_gap_days=0, deployment_regime=rec.deployment_regime
    )
    layout = dense.plan_dense_layout(blocks, epoch_length_s=rec.epoch_length_s, day_start_hour=0)
    values, mask = dense.hydrate_epochs(
        epochs, layout, channels=[channel, "_wear"], epoch_length_s=rec.epoch_length_s,
        dtype=np.float64,
    )
    per_day = dense.epochs_per_day(rec.epoch_length_s)

    valid = {}
    if len(rec.daily):
        for d, v in zip(pd.to_datetime(rec.daily["date"]), rec.daily["is_valid_day"]):
            valid[pd.Timestamp(d)] = None if pd.isna(v) else bool(v)

    def state_on(day: pd.Timestamp) -> str | None:
        hit = rec.labels[(rec.labels["start"] <= day) & (rec.labels["end"] >= day)]
        return None if hit.empty else str(hit["state"].iloc[0])

    rows: list[DayRow | GapRow] = []
    previous = None
    for _, block in layout.iterrows():
        if previous is not None:
            n_missing = int((block["first_date"] - previous["last_date"]).days) - 1
            if n_missing > 0:
                rows.append(_gap(previous, block, n_missing, rec.deployment_regime))
        start = int(block["row_start"])
        for i in range(int(block["n_days"])):
            date = pd.Timestamp(block["first_date"]) + pd.Timedelta(days=i)
            sl = slice(start + i * per_day, start + (i + 1) * per_day)
            v = np.where(mask[sl, 0], values[sl, 0], np.nan)
            w = np.where(mask[sl, 1], values[sl, 1], NO_EPOCH).astype(np.int8)
            rows.append(DayRow(date=date, values=v, wear=w,
                               is_valid_day=valid.get(date), label_state=state_on(date)))
        previous = block

    all_values = np.concatenate([r.values for r in rows if isinstance(r, DayRow)]) if rows else np.array([])
    shown = np.log1p(np.clip(all_values, 0, None)) if log else all_values
    colour_scale = _scale(shown, channel, rec.epoch_length_s, kind=scale, log=log)
    if log and scale == SCALE_FIXED_KIND:
        colour_scale = dataclasses.replace(
            colour_scale, vmin=float(np.log1p(colour_scale.vmin)), vmax=float(np.log1p(colour_scale.vmax))
        )

    return Actigram(
        participant_id=rec.participant_id,
        channel=channel,
        label=recording_view.channel_label(channel, rec.devices),
        epoch_length_s=rec.epoch_length_s,
        epochs_per_day=per_day,
        rows=rows,
        sleep=_sleep_marks(rec, {r.date for r in rows if isinstance(r, DayRow)}),
        scale=colour_scale,
        label_states=rec.label_states,
        deployment_regime=rec.deployment_regime,
    )


def _gap(previous, block, n_missing: int, regime: str | None) -> GapRow:
    first = pd.Timestamp(previous["last_date"]) + pd.Timedelta(days=1)
    return gap_row(first, n_missing, regime=regime,
                   crosses_sessions=previous["session_id"] != block["session_id"])


def gap_row(
    first_date: pd.Timestamp, n_days: int, *, regime: str | None, crosses_sessions: bool
) -> GapRow:
    """What a run of missing days is, and whether it collapses to one divider.

    The one statement of the gap rule (module docstring) for every recording
    view that lays days out in rows: the actigram, and the sleep diary.

    Parameters
    ----------
    first_date : pandas.Timestamp
        The first missing day.
    n_days : int
        How many days are missing.
    regime : str or None
        The root's ``DeploymentRegime``.
    crosses_sessions : bool
        Whether the days either side belong to different sessions -- on an
        episodic root, that makes the gap the study calendar.
    """
    if regime is None:
        kind = GAP_UNDECLARED
    elif regime == "episodic" and crosses_sessions:
        kind = GAP_NO_DEVICE
    else:
        kind = GAP_NO_DATA
    collapsed = kind == GAP_NO_DEVICE or n_days > GAP_COLLAPSE_DAYS
    return GapRow(first_date=pd.Timestamp(first_date), n_days=int(n_days), kind=kind,
                  collapsed=collapsed)


#: The width a folded gap takes on a :class:`FoldedAxis`, as a share of the
#: recorded stretches' total length, and never less than one day. A display
#: choice: wide enough to hold the gap's name.
FOLD_SHARE: float = 0.08


@dataclasses.dataclass(frozen=True)
class AxisPiece:
    """One stretch of a :class:`FoldedAxis`: calendar ``[start, end)`` drawn from ``x0`` to ``x1``.

    ``gap`` is the folded gap the piece stands for, ``None`` for a stretch drawn
    at its true width (recorded days, and holes too short to fold).
    """

    start: pd.Timestamp
    end: pd.Timestamp
    x0: float
    x1: float
    gap: GapRow | None = None


@dataclasses.dataclass(frozen=True)
class FoldedAxis:
    """A time axis with the actigram's collapsed gaps folded to named breaks.

    Positions are in days from the first recorded day. Inside a stretch a day
    is a day; a folded gap, however long, takes the same narrow width
    (:data:`FOLD_SHARE`). The mapping is continuous and increasing, so a span
    that crosses a fold (a label period) is drawn across it, narrowed.
    """

    pieces: tuple[AxisPiece, ...]

    @property
    def folds(self) -> tuple[AxisPiece, ...]:
        return tuple(p for p in self.pieces if p.gap is not None)

    @property
    def stretches(self) -> tuple[AxisPiece, ...]:
        return tuple(p for p in self.pieces if p.gap is None)

    def x(self, times: t.Any) -> np.ndarray:
        """Positions on the axis of ``times`` (any array of timestamps); ``NaN`` for a missing one.

        Before the first stretch and after the last, a day is a day.
        """
        stamps = pd.to_datetime(pd.Series(np.atleast_1d(times)))
        day = pd.Timedelta(days=1)
        calendar = np.array([(p.start - self.pieces[0].start) / day for p in self.pieces]
                            + [(self.pieces[-1].end - self.pieces[0].start) / day])
        drawn = np.array([p.x0 for p in self.pieces] + [self.pieces[-1].x1])
        days = ((stamps - self.pieces[0].start) / day).to_numpy(dtype="float64")
        out = np.interp(days, calendar, drawn)
        # Outside the axis's span, carry on at one day per day.
        out = np.where(days < calendar[0], drawn[0] + (days - calendar[0]), out)
        out = np.where(days > calendar[-1], drawn[-1] + (days - calendar[-1]), out)
        return np.where(np.isnan(days), np.nan, out)


def folded_axis(rec: recording_view.Recording) -> FoldedAxis:
    """The recording's time axis with every gap the actigram collapses folded.

    Read from the recorded days, with each run of missing days judged by
    :func:`gap_row` -- the actigram's and the sleep diary's rule: a gap between
    sessions on an episodic root, or a hole longer than
    :data:`GAP_COLLAPSE_DAYS`, is folded and named; a shorter hole keeps its
    true width.
    """
    days = segments.recorded_days_from_epochs(rec.epochs)
    dates = pd.to_datetime(days["date"]).dt.normalize()
    sessions = (days["session_id"].astype("string").fillna("")
                if "session_id" in days.columns else pd.Series("", index=days.index))
    # A day recorded in two sessions takes the first: only a change across a gap matters.
    session_of = dict(zip(dates[::-1], sessions[::-1]))
    ordered = sorted(set(dates))
    day = pd.Timedelta(days=1)
    if not ordered:
        raise ValueError(f"{rec.participant_id} has no recorded day to lay an axis over.")

    runs: list[tuple[pd.Timestamp, pd.Timestamp, GapRow | None]] = []
    start = previous = ordered[0]
    for current in ordered[1:]:
        missing = (current - previous).days - 1
        if missing > 0:
            gap = gap_row(previous + day, missing, regime=rec.deployment_regime,
                          crosses_sessions=session_of[previous] != session_of[current])
            if gap.collapsed:
                runs.append((start, previous + day, None))
                runs.append((previous + day, current, gap))
                start = current
        previous = current
    runs.append((start, previous + day, None))

    recorded = sum((end - first) / day for first, end, gap in runs if gap is None)
    width = max(1.0, FOLD_SHARE * recorded)
    pieces, x = [], 0.0
    for first, end, gap in runs:
        span = width if gap is not None else (end - first) / day
        pieces.append(AxisPiece(start=first, end=end, x0=x, x1=x + span, gap=gap))
        x += span
    return FoldedAxis(pieces=tuple(pieces))


def _sleep_marks(rec: recording_view.Recording, dates: t.Collection[pd.Timestamp]) -> list[SleepMark]:
    """Split each sleep episode at midnight into per-row marks."""
    marks: list[SleepMark] = []
    episodes = rec.intervals
    if episodes.empty or not {"sleep_onset", "wake_time"} <= set(episodes.columns):
        return marks
    day = pd.Timedelta(days=1)
    for onset, wake in zip(episodes["sleep_onset"], episodes["wake_time"]):
        if pd.isna(onset) or pd.isna(wake):
            continue
        cursor = pd.Timestamp(onset)
        wake = pd.Timestamp(wake)
        while cursor < wake:
            date = cursor.normalize()
            stop = min(wake, date + day)
            if date in dates:
                marks.append(SleepMark(date=date, start=(cursor - date) / day, stop=(stop - date) / day))
            cursor = stop
    return marks


__all__ = [
    "Actigram",
    "AxisPiece",
    "FOLD_SHARE",
    "FoldedAxis",
    "folded_axis",
    "DayRow",
    "FIXED_SCALES",
    "GAP_COLLAPSE_DAYS",
    "GAP_NO_DATA",
    "GAP_NO_DEVICE",
    "GAP_UNDECLARED",
    "GapRow",
    "NOT_WORN",
    "NO_EPOCH",
    "SCALE_FIXED_KIND",
    "SCALE_PERCENTILE",
    "SCALE_PERCENTILE_KIND",
    "Scale",
    "SleepMark",
    "WEAR_UNKNOWN",
    "WORN",
    "actigram",
    "fixed_scale",
    "gap_row",
]
