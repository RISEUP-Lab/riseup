"""What a raw-sensor build will cost, worked out from the recordings' listings before any signal is read.

A build's recordings are sized from directory listings, file sizes and, for EmbracePlus, the index its first step
builds (:func:`recording_sizes`), in a unit per component (:data:`UNITS`). Two consumers read these sizes:

- the time a build will take, said before it starts (``riseup.viz.views.build_estimate``);
- the memory each participant's processing will need (:func:`memory_by_participant`), which the Preprocess page's
  effort levels and the build's own engine (``io.batch_run.run_batches``) both read, so that a build working on several
  participants at once starts the next one only when it fits (:func:`admits`).

Here, in ``preprocessing``, because the build reads them; the page imports them from here.

**Memory.** A build reads every visit's raw signal in at once and then processes the visits one at a time
(``sensors_extraction.extract_epochs``), so a participant's peak has two parts beside a fixed base: one that follows
all its files, and one that follows its largest visit (:class:`MemoryRates`). The rates are measured on participants
chosen to err high, and every participant measured is at or below them.
"""

from __future__ import annotations

import dataclasses
import typing as t
from pathlib import Path

import pandas as pd

from riseup.preprocessing.build_settings import recorded_setting
from riseup.preprocessing.io import paths

#: The components a build's cost is split into.
COMPONENT_MOVEMENT = "movement"
COMPONENT_EDA = "skin conductance"
COMPONENT_PULSE = "pulse"
COMPONENT_PULSE_QUALITY = "pulse quality"
COMPONENTS: tuple[str, ...] = (COMPONENT_MOVEMENT, COMPONENT_EDA, COMPONENT_PULSE, COMPONENT_PULSE_QUALITY)

#: The sensor (``--sensors``) each component belongs to.
COMPONENT_SENSOR: dict[str, str] = {
    COMPONENT_MOVEMENT: "accelerometer",
    COMPONENT_EDA: "eda",
    COMPONENT_PULSE: "bvp",
    COMPONENT_PULSE_QUALITY: "bvp",
}

UNIT_MB = "MB"
UNIT_MSAMPLES = "million samples"

#: Which unit each pathway's components are counted in.
UNITS: dict[str, dict[str, str]] = {
    "e4": dict.fromkeys(COMPONENTS, UNIT_MB),
    "axivity": {COMPONENT_MOVEMENT: UNIT_MB},
    "eplus": {COMPONENT_MOVEMENT: UNIT_MB, COMPONENT_EDA: UNIT_MSAMPLES,
              COMPONENT_PULSE: UNIT_MSAMPLES, COMPONENT_PULSE_QUALITY: UNIT_MSAMPLES},
}


def recording_sizes(root: paths.StorePath, pathway: str) -> pd.DataFrame:
    """Every recording the pathway would build from, with each component's size in its unit.

    One row per recording: ``participant_id`` (``None`` where the root does
    not say: an E4 vendor export's recording no participants row names),
    ``recording``, ``duration_h`` where the listing knows it
    (EmbracePlus's index; ``NaN`` elsewhere), then one column per component of
    :data:`UNITS` [pathway]. Reads listings, file sizes and, for EmbracePlus,
    the segment index; never a signal.

    Raises
    ------
    ValueError
        The pathway has no size measure here, or the root cannot be listed
        (for EmbracePlus: the recordings are not indexed yet).
    """
    if paths.is_remote(root):
        raise ValueError("a time estimate is made for a dataset on this computer only")
    if pathway == "e4":
        return _e4_sizes(Path(root))
    if pathway == "axivity":
        return _axivity_sizes(Path(root))
    if pathway == "eplus":
        return _eplus_sizes(Path(root))
    raise ValueError(f"no time estimate for the {pathway!r} pathway")


def _mb(n_bytes: float) -> float:
    return n_bytes / 1e6


def _e4_sizes(root: Path) -> pd.DataFrame:
    from riseup.preprocessing.datasets.e4 import fetch

    generic = fetch.detect_layout(root) == fetch.LAYOUT_GENERIC
    owners = {} if generic else _e4_vendor_owners(root)
    stream_of = {COMPONENT_MOVEMENT: "ACC", COMPONENT_EDA: "EDA", COMPONENT_PULSE: "BVP",
                 COMPONENT_PULSE_QUALITY: "BVP"}
    rows = []
    for label, folder in sorted(fetch.list_recordings(root).items()):
        files = fetch.stream_files(folder)
        row = {"participant_id": label.split("/")[0] if generic else owners.get(label), "recording": label}
        for component, stream in stream_of.items():
            row[component] = _mb(sum((folder / name).stat().st_size for name in files.get(stream, ())))
        rows.append(row)
    return pd.DataFrame(rows, columns=["participant_id", "recording", "duration_h", *COMPONENTS])


def _e4_vendor_owners(root: Path) -> dict[str, str]:
    """Each recording's participant on an E4 vendor export, whose folders are export codes carrying no identity.

    The runner's own map (``fetch.read_session_index``: the participants file's row naming the recording's
    ``session_id``), so a participant is sized over the recordings the build reads for it. A recording no row names
    is absent here: the runner does not process it. A participants file that cannot be read gives an empty map, and
    each recording is then sized on its own; the runner's input gate refuses such a root before any build.
    """
    from riseup.preprocessing.datasets.e4 import fetch

    try:
        index = fetch.read_session_index(root, layout_name=fetch.LAYOUT_VENDOR)
    except (OSError, ValueError, KeyError):  # KeyError: zoneinfo's, for a zone the system does not know
        return {}
    return {str(label): str(participant) for label, participant in index["participant_id"].dropna().items()}


def _axivity_sizes(root: Path) -> pd.DataFrame:
    from riseup.preprocessing.datasets.axivity import fetch

    rows = []
    for subject in fetch.list_subjects(root):
        for session in fetch.find_sessions(root, subject):
            raw = session.get("raw_path")
            rows.append({"participant_id": subject,
                         "recording": f"{subject}/{session.get('session_id') or ''}".rstrip("/"),
                         COMPONENT_MOVEMENT: _mb(raw.stat().st_size if raw is not None and raw.exists() else 0)})
    return pd.DataFrame(rows, columns=["participant_id", "recording", "duration_h", COMPONENT_MOVEMENT])


def _eplus_sizes(root: Path) -> pd.DataFrame:
    from riseup.preprocessing.datasets.eplus import fetch

    try:
        deployments, segments = fetch.read_index(root)
    except (FileNotFoundError, ValueError) as error:
        raise ValueError(f"index the recordings first ({error})") from error
    usable = deployments[deployments["reconciliation"] == fetch.ADAPTABLE_STATE]
    samples = (segments[segments["deployment_id"].isin(usable["deployment_id"])]
               .groupby(["deployment_id", "stream"])["n_samples"].sum().unstack(fill_value=0))
    rows = []
    for row in usable.itertuples():
        counts = samples.loc[row.deployment_id] if row.deployment_id in samples.index else {}
        rows.append({
            "participant_id": row.participant_id, "recording": row.deployment_id,
            "duration_h": float(row.duration_h),
            COMPONENT_MOVEMENT: _mb(row.n_bytes),
            COMPONENT_EDA: float(counts.get("eda", 0)) / 1e6,
            COMPONENT_PULSE: float(counts.get("bvp", 0)) / 1e6,
            COMPONENT_PULSE_QUALITY: float(counts.get("bvp", 0)) / 1e6,
        })
    return pd.DataFrame(rows, columns=["participant_id", "recording", "duration_h", *COMPONENTS])


def within_gate(sizes: pd.DataFrame, min_session_hours: float | None) -> pd.DataFrame:
    """The recordings a build would keep under ``--min-session-hours``, where their duration is known.

    A recording whose duration the listing does not give (an E4 or Axivity
    file, before the runner measures it) is kept: the estimate then counts it.
    """
    if not min_session_hours:
        return sizes
    known = sizes["duration_h"].notna()
    return sizes[~known | (sizes["duration_h"] >= float(min_session_hours))]


def chosen_sizes(sizes: pd.DataFrame, values: t.Mapping[str, t.Any]) -> pd.DataFrame:
    """The recordings a build with ``values`` reads: those within ``--min-session-hours`` (:func:`within_gate`), of
    the ``participants`` named, where recordings can be told apart by person."""
    sizes = within_gate(sizes, values.get("min_session_hours"))
    chosen = recorded_setting(values, "participants")
    if chosen and sizes["participant_id"].notna().all():
        sizes = sizes[sizes["participant_id"].isin(set(chosen))]
    return sizes


# --- memory: see the module docstring --------------------------------------------------------------------------

#: The memory configurations measured: movement alone, and every signal. A build of some signals but not all is
#: estimated with every signal's rates over the files it reads, which errs high.
MEMORY_MOVEMENT = "movement"
MEMORY_EVERY = "every signal"


@dataclasses.dataclass(frozen=True)
class MemoryRates:
    """One pathway's measured peak memory for one participant, in one configuration.

    ``base_bytes + per_unit_all x units of all its recordings + per_unit_largest_visit x units of its largest``,
    in :func:`memory_components`' units. Fitted by least squares and raised until no participant measured was above
    it, on participants chosen to err high, each built alone (:attr:`measured` says where and on whom).

    Attributes
    ----------
    base_bytes : int
    per_unit_all : float
        Bytes per unit of all a participant's recordings.
    per_unit_largest_visit : float
        Bytes per unit of its largest recording.
    measured : str
        Where and on whom, in a sentence.
    """

    base_bytes: int
    per_unit_all: float
    per_unit_largest_visit: float
    measured: str


_E4_MEMORY_MEASURED: str = (
    "2026-11-25, a Windows laptop: measured on real E4 recordings, on participants chosen to err high (the "
    "largest over several visits, the largest single visit, the smallest), each built alone; every participant "
    "measured is at or below the fit")

#: How the Axivity and EmbracePlus rates were measured: on a Mac, with the allocator returning the memory it frees, as
#: the dashboard's runs and a build's worker processes are given it (``io.processes.return_freed_memory``). A build's
#: peak is the higher of its peak resident memory (``io.processes.peak_rss_bytes``) and macOS's peak memory footprint,
#: which also counts what macOS has compressed. The E4 rates are a Windows laptop's peak working set, the same kind of
#: figure as the resident peak.
_MAC_MEMORY_MEASURED: str = (
    "2026-12-02, an Apple M4 Pro Mac, the higher of peak resident memory and peak memory footprint, with "
    "MallocLargeCache=0: measured on real {format} recordings, on {whom}, each built alone, {kept}; every build "
    "measured is at or below the fit")

_AXIVITY_MEMORY_MEASURED: str = _MAC_MEMORY_MEASURED.format(
    format="Axivity",
    whom="every participant, and single visits and pairs of visits built as participants of their own",
    kept="the highest of several repeats kept")

_EPLUS_MEMORY_MEASURED: str = _MAC_MEMORY_MEASURED.format(
    format="EmbracePlus", whom="participants chosen to err high (the largest over several visits, the largest single "
    "visit, the smallest)", kept="with movement alone and with every signal, the higher kept for both, since both "
    "decode the whole file")

#: The memory of a build's coordinating process, which starts the workers and writes every file: measured as a runner
#: that processes nobody (the interpreter and the libraries it loads), 0.24 GB on the computer the E4 rates were
#: measured on. It is not running yet when the free memory is read, so it is added to what the workers need.
COORDINATOR_BYTES: int = 250_000_000

#: The measured memory, per pathway and configuration. A pathway with no entry is judged by its cores alone.
MEMORY_RATES: dict[str, dict[str, MemoryRates]] = {
    "axivity": {
        MEMORY_MOVEMENT: MemoryRates(base_bytes=773_400_496, per_unit_all=6_105_085.0,
                                     per_unit_largest_visit=12_425_639.0, measured=_AXIVITY_MEMORY_MEASURED),
    },
    "e4": {
        MEMORY_MOVEMENT: MemoryRates(base_bytes=404_446_812, per_unit_all=24_277_983.0, per_unit_largest_visit=0.0,
                                     measured=_E4_MEMORY_MEASURED),
        MEMORY_EVERY: MemoryRates(base_bytes=1_408_819_693, per_unit_all=4_895_562.0,
                                  per_unit_largest_visit=22_774_110.0, measured=_E4_MEMORY_MEASURED),
    },
    "eplus": {
        MEMORY_MOVEMENT: MemoryRates(base_bytes=2_516_733_245, per_unit_all=18_973_138.0,
                                     per_unit_largest_visit=11_604_741.0, measured=_EPLUS_MEMORY_MEASURED),
        MEMORY_EVERY: MemoryRates(base_bytes=2_516_733_245, per_unit_all=18_973_138.0,
                                  per_unit_largest_visit=11_604_741.0, measured=_EPLUS_MEMORY_MEASURED),
    },
}


def memory_components(pathway: str, configuration: str) -> tuple[str, ...]:
    """The components whose units a configuration's memory follows: movement's alone, or every signal's files
    (pulse quality reads pulse's files, so is not counted twice). EmbracePlus's files hold every stream compressed
    together and are all decoded, so its movement MB is the whole file whatever is processed."""
    if pathway == "eplus" or configuration == MEMORY_MOVEMENT:
        return (COMPONENT_MOVEMENT,)
    return tuple(c for c in UNITS[pathway] if c != COMPONENT_PULSE_QUALITY)


def memory_configuration(values: t.Mapping[str, t.Any]) -> str:
    """:data:`MEMORY_MOVEMENT` where only movement is processed (``sensors``; absent on a movement-only pathway),
    else :data:`MEMORY_EVERY`."""
    sensors = values.get("sensors")
    return MEMORY_MOVEMENT if not sensors or set(sensors) == {COMPONENT_SENSOR[COMPONENT_MOVEMENT]} else MEMORY_EVERY


def memory_by_participant(sizes: pd.DataFrame, pathway: str, values: t.Mapping[str, t.Any]) -> pd.Series | None:
    """Each participant's estimated peak memory in bytes for a build with ``values``, largest first; ``None`` where
    the pathway's memory is not measured. A recording whose participant :func:`recording_sizes` does not know (on an
    E4 vendor export, one no participants row names) counts as a participant of its own, keyed by the recording.

    Parameters
    ----------
    sizes : pandas.DataFrame
        :func:`recording_sizes` for the root.
    pathway : str
    values : mapping
        The pane's settings by ``dest`` (``sensors``, ``participants``, ``min_session_hours``).
    """
    configuration = memory_configuration(values)
    rates = MEMORY_RATES.get(pathway, {}).get(configuration) or MEMORY_RATES.get(pathway, {}).get(MEMORY_EVERY)
    sizes = chosen_sizes(sizes, values)
    if rates is None or sizes.empty:
        return None
    units = sizes[list(memory_components(pathway, configuration))].sum(axis=1)
    person = sizes["participant_id"].where(sizes["participant_id"].notna(), sizes["recording"])
    per_person = units.groupby(person).agg(["sum", "max"])
    peak = rates.base_bytes + rates.per_unit_all * per_person["sum"] + rates.per_unit_largest_visit * per_person["max"]
    return peak.sort_values(ascending=False)


def memory_for_build(root: paths.StorePath, pathway: str, values: t.Mapping[str, t.Any]) -> dict[str, float] | None:
    """Each participant's estimated memory for a build of ``root`` with ``values`` (a runner's arguments by
    ``dest``), as the engine takes it (``io.batch_run.run_batches``' ``memory_bytes``); ``None`` where the pathway's
    memory is not measured or the recordings cannot be listed, and the build then runs without it."""
    try:
        sizes = recording_sizes(root, pathway)
    except (ValueError, OSError):
        return None
    estimates = memory_by_participant(sizes, pathway, values)
    return None if estimates is None else {str(k): float(v) for k, v in estimates.items()}


def admits(running_bytes: t.Iterable[float], next_bytes: float, *, budget_bytes: float, workers: int) -> bool:
    """Whether a build working on several participants at once may start the next one now: the one rule, read by the
    engine (``io.batch_run``) and by the page's time estimate (:func:`scheduled_seconds`).

    It may when fewer than ``workers`` are running and the estimates of those running and of the next fit in
    ``budget_bytes`` (the memory free when the build started). With nobody running it always may, so a participant
    larger than the budget still runs, alone. Participants start in their order: the next waits, never a later one.
    """
    running = list(running_bytes)
    if not running:
        return True
    return len(running) < workers and sum(running) + next_bytes <= budget_bytes


def scheduled_seconds(seconds: t.Sequence[float], memory: t.Sequence[float], *, workers: int,
                      budget_bytes: float | None) -> float:
    """How long participants taking ``seconds`` each, in this order, take with ``workers`` at once under
    :func:`admits`: a replay of the engine's own rule. ``budget_bytes`` ``None`` admits by the count alone."""
    budget = float("inf") if budget_bytes is None else float(budget_bytes)
    running: list[tuple[float, float]] = []  # (finishes at, bytes)
    now = 0.0
    for took, needs in zip(seconds, memory, strict=True):
        while running and not admits([b for _, b in running], needs, budget_bytes=budget, workers=workers):
            now = max(now, min(end for end, _ in running))
            running = [(end, b) for end, b in running if end > now]
        running.append((now + float(took), float(needs)))
    return max([now, *(end for end, _ in running)])


__all__ = [
    "COMPONENTS",
    "COMPONENT_EDA",
    "COMPONENT_MOVEMENT",
    "COMPONENT_PULSE",
    "COMPONENT_PULSE_QUALITY",
    "COMPONENT_SENSOR",
    "COORDINATOR_BYTES",
    "MEMORY_EVERY",
    "MEMORY_MOVEMENT",
    "MEMORY_RATES",
    "MemoryRates",
    "UNITS",
    "UNIT_MB",
    "UNIT_MSAMPLES",
    "admits",
    "chosen_sizes",
    "memory_by_participant",
    "memory_for_build",
    "memory_components",
    "memory_configuration",
    "recording_sizes",
    "scheduled_seconds",
    "within_gate",
]
