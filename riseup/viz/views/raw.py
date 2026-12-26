"""The device's own recording, under the canonical tables: read through its adapter.

The raw half of the isolated view. **One
reader per device, one plotter per modality**: a window is read
through the pathway's own ``fetch`` → ``adapt``, so what is drawn is the raw
signal table the pipeline consumes, and nothing downstream of here branches on
a device.

**What a window costs differs by format, and the page says so before reading**
(:func:`read_cost`). E4 rows are arithmetic in a CSV and EmbracePlus's segment
index names the files a window needs, so both read only the window
(:func:`supports_windowed_read`). An Axivity ``.cwa`` is read whole (its
reader has no windowed read), so an Axivity session costs seconds and
several GB of memory for a week-long file, and the caller keeps **one
recording in memory at a time**, slicing it with
:func:`slice_frames`.

**Every time here is local and naive**, like the frames the adapters build and
like every other recording view: a session's extent, the window asked for, and
the samples drawn are all on the device's own clock. The conversions that the
formats need -- E4 stores a UTC start, EmbracePlus's index is UTC -- happen at
the reader, never in the page.

**Local only.** A bucket root is refused: the raw pane exists for the cohorts
whose device files sit on this machine, and All of Us -- the only cohort on
the governed platform -- has no raw signal at all, so the memory rule and the
egress rule are never in force on the same screen.
"""

from __future__ import annotations

import dataclasses
import pathlib
import typing as t

import pandas as pd

from riseup.preprocessing import rawsignal
from riseup.preprocessing import timebase
from riseup.preprocessing.provenance import ParticipantRefused
from riseup.viz.views import preprocess as preprocess_view
from riseup.viz.views import qc_record as qc_record_view
from riseup.viz.views import recording as recording_view

#: The pathways whose files this pane can read, by ``views.preprocess.PATHWAYS`` key.
#: All of Us is absent because it has no raw signal (said so only where it is
#: installed: elsewhere it is a pathway with no reader), and "bring your own
#: tables" because it has no reader.
RAW_PATHWAYS: tuple[str, ...] = ("axivity", "e4", "eplus")

#: Those of them whose format lets a window be read without the recording
#: (:func:`supports_windowed_read`). A test holds it inside :data:`RAW_PATHWAYS`.
WINDOWED_PATHWAYS: tuple[str, ...] = ("e4", "eplus")

#: Said where a root has recordings in a format no adapter reads yet. It names
#: what can be read rather than leaving the reader to guess.
NO_READER: str = (
    "RISE UP has no reader for these files yet. It can read Axivity `.cwa`, Empatica E4 CSV "
    "exports and Empatica EmbracePlus Avro."
)

#: Said on a dataset whose tables were not built from device files.
NO_RAW_SIGNAL: str = (
    "All of Us provides Fitbit summaries, not raw sensor data, so there is nothing underneath "
    "the canonical tables to show here."
)

#: Each modality in words, as Preprocess names the signals it processes.
MODALITY_LABELS: dict[str, str] = {
    m: preprocess_view.choice_words("sensors", m)
    for m in (rawsignal.MODALITY_ACCELEROMETER, rawsignal.MODALITY_EDA, rawsignal.MODALITY_BVP)
}

#: The same, short, for a sentence that lists them with their sampling rates.
MODALITY_SHORT: dict[str, str] = {
    rawsignal.MODALITY_ACCELEROMETER: "movement",
    rawsignal.MODALITY_EDA: "EDA",
    rawsignal.MODALITY_BVP: "BVP",
}

#: The canonical channel each modality is summarised by, in the order tried.
#: The raw pane draws the first one this participant has values for, beneath
#: the samples it was computed from -- the comparison the pane exists for.
CANONICAL_OF_MODALITY: dict[str, tuple[str, ...]] = {
    rawsignal.MODALITY_ACCELEROMETER: ("enmo", "mad"),
    rawsignal.MODALITY_EDA: ("eda_scl_mean", "eda_valid_fraction"),
    rawsignal.MODALITY_BVP: ("hr_avg", "bvp_quality_mean"),
}

#: Window lengths offered, in minutes. A span past a day needs a second click,
#: which is the caller's to ask.
WINDOW_MINUTES: tuple[int, ...] = (15, 60, 180, 360, 1440)



def window_words(minutes: int) -> str:
    """A window length as the picker says it: ``15 min``, ``1 h``, ``1 day``."""
    minutes = int(minutes)
    if minutes % 1440 == 0:
        days = minutes // 1440
        return "1 day" if days == 1 else f"{days} days"
    if minutes % 60 == 0:
        return f"{minutes // 60} h"
    return f"{minutes} min"


#: Past this, a window is a deliberate choice rather than a default.
CONFIRM_ABOVE_MINUTES: int = 1440


class RawNotReadable(RuntimeError):
    """The device's files cannot be read here, and the message says why."""


@dataclasses.dataclass(frozen=True)
class RawSession:
    """One session (or deployment) of a participant's original recording."""

    session_id: str
    start: pd.Timestamp | None
    end: pd.Timestamp | None
    n_bytes: int | None

    def label(self) -> str:
        if self.start is None:
            return self.session_id
        return f"{self.session_id} · {self.start:%d %b %Y}"


@dataclasses.dataclass(frozen=True)
class RawFrames:
    """The raw signal table of one window (or session), one frame per modality.

    Attributes
    ----------
    frames : dict
        ``rawsignal.MODALITY_* -> DataFrame`` with ``time`` first, each on its
        own axis at its own rate.
    rates : dict
        The measured rate per modality, in Hz.
    breaks : dict
        Per modality, the sample indices where the axis stops being continuous
        (``timebase.find_breaks``), so nothing is drawn joined across a hole.
    time_axis : str
        ``"recorded"`` or ``"reconstructed"``, from the adapter's own sidecar.
    """

    participant_id: str
    session_id: str
    pathway: str
    frames: dict[str, pd.DataFrame]
    rates: dict[str, float]
    breaks: dict[str, list[int]]
    time_axis: str | None
    source: str | None

    @property
    def start(self) -> pd.Timestamp | None:
        starts = [f["time"].iloc[0] for f in self.frames.values() if len(f)]
        return min(starts) if starts else None

    @property
    def end(self) -> pd.Timestamp | None:
        ends = [f["time"].iloc[-1] for f in self.frames.values() if len(f)]
        return max(ends) if ends else None

    @property
    def n_samples(self) -> int:
        return int(sum(len(f) for f in self.frames.values()))


@dataclasses.dataclass(frozen=True)
class ReadCost:
    """What reading a window will do, before it is done."""

    n_bytes: int | None
    windowed: bool
    words: str


def supports_windowed_read(pathway: str) -> bool:
    """Whether this pathway can read a window without reading the recording."""
    return pathway in WINDOWED_PATHWAYS


def pathway_label(pathway: str) -> str:
    """The pathway in the reader's words, from the one definition of them."""
    return preprocess_view.PATHWAYS[pathway].label


def _bytes_words(n_bytes: int | None) -> str:
    if not n_bytes:
        return ""
    return f"{n_bytes / 1024 ** 2:,.0f} MB"


def read_cost(pathway: str, session: RawSession) -> ReadCost:
    """What a first read of this session costs, in the reader's words."""
    if supports_windowed_read(pathway):
        return ReadCost(session.n_bytes, True,
                        "Only the part of the recording you are looking at is read.")
    size = _bytes_words(session.n_bytes)
    return ReadCost(
        session.n_bytes, False,
        (f"This recording is one file of {size}. " if size else "")
        + "Axivity files cannot be read a part at a time, so the whole recording is read and "
        "kept while you move the window. It is released when you open another recording.",
    )


# --------------------------------------------------------------------------
# Per pathway: the sessions, and the read
# --------------------------------------------------------------------------


def _axivity_sessions(root, participant_id: str) -> list[RawSession]:
    from riseup.preprocessing.datasets.axivity import fetch

    out = []
    for session in fetch.find_sessions(root, participant_id):
        raw = session.get("raw_path")
        size = raw.stat().st_size if raw is not None and raw.exists() else None
        out.append(RawSession(str(session.get("session_id") or ""), None, None, size))
    return out


def _e4_sessions(root, participant_id: str) -> list[RawSession]:
    from riseup.preprocessing.datasets.e4 import fetch

    # The index is keyed by recording (the pair, in either layout), and only
    # recordings actually on disk have files to read: the participants file
    # may name more.
    layout_name = fetch.detect_layout(root)
    index = fetch.read_session_index(root, layout_name=layout_name)
    mine = index[index["participant_id"].astype(str) == str(participant_id)]
    on_disk = fetch.list_recordings(root)
    out = []
    for label, row in mine.iterrows():
        if label not in on_disk:
            continue
        directory, session_id = on_disk[label], str(row["session_id"])
        try:
            acc = fetch.find_stream_file(directory, "ACC")
        except (FileNotFoundError, ValueError):
            # One session without a readable accelerometer file must not hide
            # the participant's other recordings: it is listed, with no dates.
            out.append(RawSession(session_id, None, None, None))
            continue
        # Its own first two rows give the start; duration=0 reads no samples.
        # The end is the start plus the file's measured length, so the page
        # offers only the days this session ran, not the participant's others.
        header = fetch.read_stream(directory, "ACC", start=None, duration=0.0)
        if header["t0_unix"] is None:
            # An empty file states no start (one holding its header alone does, and
            # is listed from it with no length): listed with no dates, as a session
            # without the file is.
            out.append(RawSession(session_id, None, None, None))
            continue
        timezone = str(row["timezone"])
        seconds = fetch.measure_duration_hours(directory) * 3600.0
        out.append(RawSession(
            session_id,
            _local(header["t0_unix"], timezone),
            _local(header["t0_unix"] + seconds, timezone),
            acc.stat().st_size,
        ))
    return out


def _local(unix_s: float, timezone: str) -> pd.Timestamp:
    """A UNIX instant on the recording's own clock, naive -- as its frames are."""
    return pd.Timestamp(unix_s, unit="s", tz="UTC").tz_convert(timezone).tz_localize(None)


def _unix(local: pd.Timestamp, timezone: str) -> float:
    """The inverse of :func:`_local`. A clock change is resolved rather than refused."""
    return (
        pd.Timestamp(local)
        .tz_localize(timezone, ambiguous=True, nonexistent="shift_forward")
        .timestamp()
    )


def _eplus_local_extent(segments: pd.DataFrame, deployment_id: str):
    """A deployment's first and last sample on the device's local clock, or ``(None, None)``.

    The index is UTC and the frames are local, placed by **each file's own**
    ``timezone_offset_s`` (``eplus/adapt.build_block_axis``). A deployment can
    see more than one offset, and the deployment table's ``timezone_offsets_s``
    is sorted, not in recording order, so no single value converts it: the
    extent is taken over the files, each shifted by its own.
    """
    rows = segments[(segments["deployment_id"] == deployment_id)
                    & segments["first_us"].notna() & segments["last_us"].notna()]
    if rows.empty:
        return None, None
    shift_us = rows["timezone_offset_s"].astype("int64") * 1_000_000
    first = int((rows["first_us"].astype("int64") + shift_us).min())
    last = int((rows["last_us"].astype("int64") + shift_us).max())
    return pd.Timestamp(first, unit="us"), pd.Timestamp(last, unit="us")


def _eplus_sessions(root, participant_id: str) -> list[RawSession]:
    from riseup.preprocessing.datasets.eplus import fetch

    deployments, segments = fetch.read_index(root)
    mine = deployments[deployments["participant_id"].astype(str) == str(participant_id)]
    out = []
    for row in mine.to_dict("records"):
        # Local, like every time this pane shows.
        start, end = _eplus_local_extent(segments, str(row["deployment_id"]))
        out.append(RawSession(str(row["deployment_id"]), start, end, int(row["n_bytes"])))
    return out


def sessions(root, pathway: str, participant_id: str) -> tuple[RawSession, ...]:
    """The original recordings this participant has, in recording order.

    Raises
    ------
    RawNotReadable
        The pathway has no reader here, or the root is remote.
    """
    _check(root, pathway)
    readers = {"axivity": _axivity_sessions, "e4": _e4_sessions, "eplus": _eplus_sessions}
    try:
        found = readers[pathway](root, participant_id)
    except (FileNotFoundError, ValueError, KeyError, OSError) as exc:
        raise RawNotReadable(f"The original recordings could not be listed: {exc}") from exc
    return tuple(sorted(found, key=lambda s: (s.start is None, s.start, s.session_id)))


def _check(root, pathway: str) -> None:
    if pathway not in RAW_PATHWAYS:
        aou = pathway == "aou" and preprocess_view.AOU_INSTALLED
        raise RawNotReadable(NO_RAW_SIGNAL if aou else NO_READER)
    if preprocess_view.is_remote(root):
        raise RawNotReadable(
            "The original recordings are read from this machine's disk, and this dataset is in "
            "cloud storage."
        )


def _frames_of(adapted: dict) -> dict[str, pd.DataFrame]:
    frames = {}
    signal = adapted.get("signal")
    if signal is not None and len(signal):
        frames[rawsignal.MODALITY_ACCELEROMETER] = signal
    for modality, frame in (adapted.get("extra") or {}).items():
        if frame is not None and len(frame):
            frames[modality] = frame
    return frames


def _assemble(participant_id, session_id, pathway, adapted) -> RawFrames:
    frames = _frames_of(adapted)
    sidecar = adapted.get("sidecar") or {}
    rates, breaks = {}, {}
    for modality, frame in frames.items():
        time = frame["time"].to_numpy()
        rate = timebase.infer_sampling_rate(time)
        rates[modality] = float(rate)
        found = timebase.find_breaks(time, fs=rate)
        breaks[modality] = [int(i) for i in found.get("index", [])]
    return RawFrames(
        participant_id=str(participant_id),
        session_id=str(session_id),
        pathway=pathway,
        frames=frames,
        rates=rates,
        breaks=breaks,
        time_axis=sidecar.get("TimeAxis") or sidecar.get("time_axis"),
        source=sidecar.get("ManufacturersModelName"),
    )


def read_session(root, pathway: str, participant_id: str, session_id: str) -> RawFrames:
    """Read a whole session (the Axivity path), for a caller that holds one at a time."""
    _check(root, pathway)
    if pathway != "axivity":
        raise RawNotReadable(
            f"{pathway_label(pathway)} reads a window directly; read_window is the way in."
        )
    from riseup.preprocessing.datasets.axivity import adapt, fetch

    found = [s for s in fetch.find_sessions(root, participant_id)
             if str(s.get("session_id")) == str(session_id)]
    if not found:
        raise RawNotReadable(f"{participant_id} has no session {session_id!r} on disk.")
    session = found[0]
    # The reader's frame is let go once the adapter has made the table from it,
    # so the two are not both held while the rate and the breaks are found.
    try:
        adapted = adapt.adapt_session(fetch.fetch_session(session["raw_path"], session["sidecar_path"],
                                                          session_id=str(session_id)))
    except ParticipantRefused as refused:  # the adapter's own refusal, as the build would give it
        raise RawNotReadable(str(refused)) from refused
    return _assemble(participant_id, session_id, pathway, adapted)


#: What the pane says where no ``min_block_s`` is known for an EmbracePlus root's tables (:func:`blocks_kept`).
BLOCKS_UNBUILT_WORDS: str = ("The original recordings can be shown once this dataset's canonical tables have been "
                             "built on **Preprocess ▸ Canonical tables**: the shortest stretch of recording that was "
                             "kept is a setting of that run, and it is needed to show the same samples here.")


def blocks_disagree_words(recorded: float, written: float) -> str:
    """What the pane says where an unfinished build was started with another ``min_block_s`` than the one the last
    run that reached its end wrote (:func:`blocks_kept`). **Pure.**"""
    return (f"The original recordings cannot be shown yet. The shortest stretch of recording kept is a setting of the "
            f"build, and this dataset's last build, which did not finish, was started with {recorded:g} s, while the "
            f"last run to reach its end was made with {written:g} s, so RISE UP cannot tell which the tables hold. Finish "
            "or rebuild the tables on **Preprocess ▸ Canonical tables**.")


@dataclasses.dataclass(frozen=True)
class BlocksKept:
    """The ``min_block_s`` an EmbracePlus root's tables were built with, as :func:`blocks_kept` reads it.

    Attributes
    ----------
    value : float or None
        The seconds, or ``None`` where it is not known.
    words : str or None
        Where ``value`` is ``None``, why, in the pane's words.
    """

    value: float | None
    words: str | None = None


def _seconds(value: t.Any) -> float | None:
    """A number of seconds read from a file, or ``None`` where it is not one."""
    import math

    if isinstance(value, bool):
        return None
    try:
        seconds = float(value)
    except (TypeError, ValueError):
        return None
    return seconds if math.isfinite(seconds) else None


def blocks_kept(root) -> BlocksKept:
    """The ``min_block_s`` this root's EmbracePlus tables were built with, or why it is not known.

    It decides which blocks the pipeline consumed, so the pane must draw with the store's own value: with another, it
    would show samples the canonical tables beneath were never computed from. Two files say it: the build record
    (``canonical.last_build``), whose ``settings`` hold every resolved setting of the last build begun, and the
    reconciliation file the EmbracePlus runner writes at the end of each run (``fetch.RECONCILIATION_NAME`` of the
    EmbracePlus pathway), which an ``--overwrite`` build keeps until its own run ends.

    - A **finished** build's record says it.
    - An **unfinished** build's record says it where the file says the same, or nothing (no run of any build reached
      its end). Where the file says otherwise, the build may have stopped before replacing the tables, which are then
      the earlier build's, or after, which are then its own: ``None``, never a guess, with words saying why.
    - A record that states no settings (tables built before records held them), or none: the file.

    ``None`` with :data:`BLOCKS_UNBUILT_WORDS` where neither says it.
    """
    import json

    from riseup.preprocessing.io import canonical
    from riseup.preprocessing.datasets.eplus import fetch

    try:
        last = canonical.last_build(root)
    except (ValueError, OSError):  # a record that cannot be read, or a folder that cannot be listed
        last = canonical.LastBuild(canonical.BUILD_UNRECORDED)
    settings = (last.record or {}).get("settings")
    recorded = _seconds(settings.get("min_block_s")) if isinstance(settings, dict) else None
    if recorded is not None and last.state == canonical.BUILD_FINISHED:
        return BlocksKept(recorded)
    try:
        written_file = json.loads((canonical.qc_dir(pathlib.Path(root)) / fetch.RECONCILIATION_NAME)
                                  .read_text(encoding="utf-8"))
    except (OSError, ValueError):
        written_file = None
    written = _seconds(written_file.get("min_block_s")) if isinstance(written_file, dict) else None
    if recorded is None:
        return BlocksKept(written) if written is not None else BlocksKept(None, BLOCKS_UNBUILT_WORDS)
    if written is None or written == recorded:
        return BlocksKept(recorded)
    return BlocksKept(None, blocks_disagree_words(recorded, written))


def recorded_min_block_s(root) -> float | None:
    """The ``min_block_s`` this root's EmbracePlus tables were built with, or ``None``: :func:`blocks_kept`'s value."""
    return blocks_kept(root).value


def read_window(
    root, pathway: str, participant_id: str, session_id: str, *,
    start: pd.Timestamp, end: pd.Timestamp, min_block_s: float | None = None,
) -> RawFrames:
    """Read only the window, on a pathway whose format allows it.

    ``min_block_s`` is required on EmbracePlus and ignored elsewhere: it is a
    value-deciding parameter with no default (:func:`recorded_min_block_s` is
    where a caller gets the store's own).
    """
    _check(root, pathway)
    if not supports_windowed_read(pathway):
        raise RawNotReadable(
            f"{pathway_label(pathway)} cannot read part of a recording; read_session is the way in."
        )
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    if pathway == "e4":
        from riseup.preprocessing.datasets.e4 import adapt, fetch

        layout_name = fetch.detect_layout(root)
        index = fetch.read_session_index(root, layout_name=layout_name)
        label = fetch.recording_label(participant_id, session_id, layout_name=layout_name)
        if label not in index.index:
            raise RawNotReadable(f"This dataset has no session {session_id!r}.")
        meta = index.loc[label].to_dict()
        directory = fetch.recording_dir(
            root, meta["participant_id"], meta["session_id"], layout_name=layout_name
        )
        try:
            fetched = fetch.fetch_session(
                directory, meta,
                start=_unix(start, str(meta["timezone"])),
                duration=(end - start).total_seconds(),
            )
        except (FileNotFoundError, ValueError) as exc:
            raise RawNotReadable(f"This recording cannot be read: {exc}.") from exc
        if fetched["streams"]["ACC"]["n_samples"] == 0:
            # The window lies outside the recording. `adapt` refuses an empty
            # accelerometer stream (an empty *recording* must never read as a
            # participant who wore nothing); an empty *window* is ordinary,
            # and is reported as no frames.
            return RawFrames(str(participant_id), str(session_id), pathway, {}, {}, {}, None, None)
        return _assemble(participant_id, session_id, pathway, adapt.adapt_session(fetched))

    if min_block_s is None:
        raise ValueError(
            "min_block_s is required to read an EmbracePlus window: it decides which blocks "
            "are kept, and has no default (raw.recorded_min_block_s gives the store's own)"
        )
    from riseup.preprocessing.datasets.eplus import adapt, fetch

    deployments, segments = fetch.read_index(root)
    mine = deployments[deployments["deployment_id"].astype(str) == str(session_id)]
    if mine.empty:
        raise RawNotReadable(f"This dataset has no recording period {session_id!r}.")
    row = mine.to_dict("records")[0]
    # The window is local, like the frames; the index matches it against each
    # file's extent on that file's own offset (`files_covering`).
    fetched = fetch.fetch_window(
        root, row, segments=segments,
        start_us=int(start.value // 1000),
        end_us=int(end.value // 1000),
        clock="local",
        min_block_s=float(min_block_s),
    )
    if not fetched["files"]:
        raise RawNotReadable("This recording period has no files covering those hours.")
    return slice_frames(_assemble(participant_id, session_id, pathway,
                                  adapt.adapt_session(fetched)), start, end)


def slice_frames(frames: RawFrames, start: pd.Timestamp, end: pd.Timestamp) -> RawFrames:
    """Cut every modality to ``[start, end)``, keeping each on its own axis.

    The breaks are found again on the cut frame, at the rate measured on the
    whole one: a break is a sample *position*, so the uncut frame's positions
    point at the wrong samples of the cut one and a hole would be drawn joined.
    """
    start, end = pd.Timestamp(start), pd.Timestamp(end)
    cut, breaks = {}, {}
    for modality, frame in frames.frames.items():
        time = frame["time"]
        inside = frame[(time >= start) & (time < end)]
        if len(inside):
            cut[modality] = inside.reset_index(drop=True)
            found = timebase.find_breaks(cut[modality]["time"].to_numpy(),
                                         fs=frames.rates[modality])
            breaks[modality] = [int(i) for i in found["index"]]
    return dataclasses.replace(frames, frames=cut, breaks=breaks,
                               rates={m: r for m, r in frames.rates.items() if m in cut})


# --------------------------------------------------------------------------
# What preprocessing stored for the same window
# --------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class CanonicalWindow:
    """The stored epochs over the same hours, for the panel beneath the samples.

    ``limits`` is the value axis a share is drawn on (0 to 1), so a share of
    zero reads as none rather than as a line at an arbitrary height; ``None``
    lets the axis follow the values.
    """

    channel: str
    label: str
    times: pd.Series
    values: pd.Series
    epoch_length_s: int
    limits: tuple[float, float] | None = None


#: Canonical channels that are shares, drawn on a 0-1 axis.
SHARE_CHANNELS: frozenset[str] = frozenset({"eda_valid_fraction"})


def canonical_window(
    rec: recording_view.Recording, modality: str, start: pd.Timestamp, end: pd.Timestamp
) -> CanonicalWindow | None:
    """What preprocessing stored for ``modality`` over ``[start, end)``; ``None`` if nothing."""
    epochs = rec.epochs
    inside = epochs[(epochs["timestamp"] >= start) & (epochs["timestamp"] < end)]
    for channel in CANONICAL_OF_MODALITY.get(modality, ()):
        if channel in inside.columns and inside[channel].notna().any():
            return CanonicalWindow(
                channel=channel,
                label=recording_view.channel_label(channel, rec.devices),
                times=inside["timestamp"].reset_index(drop=True),
                values=inside[channel].astype("float64").reset_index(drop=True),
                epoch_length_s=rec.epoch_length_s,
                limits=(0.0, 1.0) if channel in SHARE_CHANNELS else None,
            )
    return None


#: A quality rule is named as why an hour holds no usable skin conductance when
#: it flags more than this share of the hour's samples. A display choice: it
#: decides when a sentence is shown, never what is stored.
REASON_SHARE: float = 0.5


def _eda_rules(record: t.Mapping[str, t.Any] | None, session_id: str | None) -> dict | None:
    """The EDA quality rules' settings and whether the temperature rule ran, for one session."""
    if not record:
        return None
    blocks = [((record.get("modalities") or {}).get("eda") or {})]
    for entry in record.get("sessions") or []:
        if isinstance(entry, dict) and str(entry.get("session_id")) == str(session_id):
            blocks.insert(0, ((entry.get("modalities") or {}).get("eda") or {}))
    for block in blocks:
        parameters = block.get("parameters") if isinstance(block, dict) else None
        if isinstance(parameters, dict) and parameters.get("eda_range_us"):
            return {**parameters, "temperature_rule_ran": block.get("rule_3_skipped_reason") is None}
    return None


def _share_words(share: float) -> str:
    """A share as a percentage that never rounds a few samples away: 0.9996 is "more than 99.9 %"."""
    return "more than 99.9 %" if 0.999 < share < 1 else qc_record_view.percent(share)


def _range_words(values: pd.Series, unit: str, *, digits: str) -> str:
    low, high = values.quantile([0.05, 0.95])
    low_text, high_text = format(float(low), digits), format(float(high), digits)
    return f"{low_text} {unit}" if low_text == high_text else f"{low_text}–{high_text} {unit}"


def eda_unusable_note(
    frames: RawFrames,
    rec: recording_view.Recording,
    start: pd.Timestamp,
    end: pd.Timestamp,
    record: t.Mapping[str, t.Any] | None,
) -> str | None:
    """Why no skin conductance in ``[start, end)`` counts as usable, where the record can say.

    Shown only when the device recorded skin conductance here and every stored
    epoch's usable share (``eda_valid_fraction``) is zero. The hour's raw
    samples are set against the thresholds the participant's quality record says the
    quality rules ran with (Kleckner et al. 2018): the plausible level
    (``eda_range_us``) and, where that rule ran, the skin temperature
    (``temperature_range_c``). A rule is named when it flags more than
    :data:`REASON_SHARE` of the samples, with how many it flagged. ``None``
    when the share is not zero, the record holds no thresholds, or neither rule
    explains it (the slew rule and the margin then did): nothing is guessed.
    """
    eda = frames.frames.get(rawsignal.MODALITY_EDA)
    if eda is None or "eda" not in eda.columns or not eda["eda"].notna().any():
        return None
    stamps = rec.epochs["timestamp"]
    share = rec.epochs.loc[(stamps >= start) & (stamps < end), "eda_valid_fraction"]
    share = share.dropna() if share is not None else share
    if share is None or share.empty or bool((share > 0).any()):
        return None
    rules = _eda_rules(record, frames.session_id)
    if rules is None:
        return None

    sentences = []
    level = eda["eda"].dropna()
    low, high = (float(v) for v in rules["eda_range_us"])
    for flagged, side, bound in ((level < low, "below", low), (level > high, "above", high)):
        if flagged.mean() > REASON_SHARE:
            sentences.append(
                f"Skin conductance was mostly {_range_words(level, 'µS', digits='.2g')}: "
                f"{_share_words(flagged.mean())} of the samples were {side} the "
                f"{bound:g} µS the quality rules accept."
            )
    temperature_range = rules.get("temperature_range_c")
    if rules["temperature_rule_ran"] and temperature_range and "temperature" in eda.columns:
        temperature = eda["temperature"].astype("float64")
        cold, warm = (float(v) for v in temperature_range)
        known = temperature.dropna()
        for flagged, side, bound in ((temperature < cold, "below", cold),
                                     (temperature > warm, "above", warm)):
            if len(known) and flagged.mean() > REASON_SHARE:
                sentences.append(
                    f"Skin temperature was mostly {_range_words(known, '°C', digits='.1f')}: "
                    f"{_share_words(flagged.mean())} of the samples were {side} the "
                    f"{bound:g} °C the skin-conductance rules need."
                )
    if not sentences:
        return None
    return "None of the skin conductance in these hours counts as usable. " + " ".join(sentences)


def window_note(frames: RawFrames) -> str:
    """How to read the raw panels: how many samples, drawn as density."""
    n = frames.n_samples
    rates = ", ".join(f"{MODALITY_SHORT.get(m, m)} {r:,.0f} Hz" for m, r in frames.rates.items())
    return (f"Every raw sample is drawn: {n:,} points in this window ({rates}), as density "
            "rather than a line.")


__all__ = [
    "CANONICAL_OF_MODALITY",
    "CONFIRM_ABOVE_MINUTES",
    "CanonicalWindow",
    "MODALITY_LABELS",
    "MODALITY_SHORT",
    "NO_RAW_SIGNAL",
    "NO_READER",
    "RAW_PATHWAYS",
    "RawFrames",
    "RawNotReadable",
    "RawSession",
    "ReadCost",
    "WINDOWED_PATHWAYS",
    "WINDOW_MINUTES",
    "REASON_SHARE",
    "SHARE_CHANNELS",
    "canonical_window",
    "eda_unusable_note",
    "pathway_label",
    "read_cost",
    "read_session",
    "read_window",
    "recorded_min_block_s",
    "BLOCKS_UNBUILT_WORDS",
    "BlocksKept",
    "blocks_disagree_words",
    "blocks_kept",
    "sessions",
    "slice_frames",
    "supports_windowed_read",
    "window_note",
    "window_words",
]
