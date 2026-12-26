"""How long a build of the canonical tables will take, said before it starts.

A build's time is modelled as a fixed cost per recording plus, for each signal
processed, a cost per unit of that signal's recording files::

    seconds = per_recording_s x recordings + sum(per_unit_s[c] x units[c] for each component c)

The rates are a property of the code and the computer, not of a dataset, so
one measurement serves any dataset in a format RISE UP builds from. They were
measured on the computer :data:`BUILD_RATES` names, and checked against full
builds already timed; :class:`Rates` records both. The dataset contributes only
its sizes, read from directory listings, file sizes and, for EmbracePlus, the
index its first step builds (:func:`recording_sizes`): no signal is read, so the
estimate takes seconds on any cohort.

A component's unit is what its cost scales with and can be known without
reading the signal: the megabytes of an E4 stream's CSV or an Axivity ``.cwa``
file, and for EmbracePlus, whose files hold every stream compressed together,
the megabytes of the files for movement (they are all decoded) and the samples
of a stream for skin conductance and pulse.

The estimate is for a computer like the one measured, and the page says so: a
fast one, so on another computer a build may take several times longer, and
longer still on battery, which the page says too (:data:`ELSEWHERE_WORDS`). A
mid-range Windows laptop on mains power has been timed at about six times the
estimate, and about twice that on battery. It is not adjusted to the computer
the app runs on:
that would mean timing a sample of the processing before every estimate, and
once a run has written two batches its own pace, on its own computer, replaces
this anyway (``preprocess.time_left``).

The recordings' sizes and the memory each participant needs are ``riseup.preprocessing.build_cost``'s,
because the build reads them too; they are imported here.
"""

from __future__ import annotations

import dataclasses
import typing as t

import pandas as pd

from riseup.preprocessing.build_cost import (  # noqa: F401 -- the sizes and the memory model, read here too
    COMPONENT_EDA,
    COMPONENT_MOVEMENT,
    COMPONENT_PULSE,
    COMPONENT_PULSE_QUALITY,
    COMPONENT_SENSOR,
    COMPONENTS,
    COORDINATOR_BYTES,
    MEMORY_EVERY,
    MEMORY_MOVEMENT,
    MEMORY_RATES,
    UNIT_MB,
    UNIT_MSAMPLES,
    UNITS,
    MemoryRates,
    admits,
    chosen_sizes,
    memory_by_participant,
    memory_components,
    memory_configuration,
    recording_sizes,
    scheduled_seconds,
    within_gate,
)
from riseup.viz.words import plural

@dataclasses.dataclass(frozen=True)
class Rates:
    """One pathway's measured build costs.

    Attributes
    ----------
    per_recording_s : float
        Seconds per recording that no signal's size explains: setting up, the
        session reconciliation, writing the tables.
    per_unit_s : dict
        Seconds per unit (:data:`UNITS`) of each component.
    measured : str
        Where and how the rates were measured, in a sentence.
    checked : str
        The full builds the rates were checked against, and how close they came.
    """

    per_recording_s: float
    per_unit_s: dict[str, float]
    measured: str
    checked: str


#: The measured rates, per pathway. A pathway with no entry gets no estimate.
#: The fixed cost per recording fitted below zero on every pathway measured, so
#: it is held at none: a recording's cost is its signals'.
BUILD_RATES: dict[str, Rates] = {
    "e4": Rates(
        per_recording_s=0.0,
        per_unit_s={COMPONENT_MOVEMENT: 0.0573, COMPONENT_EDA: 5.65, COMPONENT_PULSE: 0.268,
                    COMPONENT_PULSE_QUALITY: 0.683},
        measured="2026-10-28, Apple M4 Pro: a sample of Empatica E4 recordings spread over the "
                 "range of sizes; a second run gave every rate within 6 %",
        checked="a full build of 265 recordings with every sensor and pulse quality, one "
                "participant at a time, with the current pulse correction (Kubios), took 7 h 20 min "
                "on the same computer; the model gives 7 h 30 min, about 2 % high. The correction "
                "made pulse about four times as costly per MB",
    ),
    "eplus": Rates(
        per_recording_s=0.0,
        per_unit_s={COMPONENT_MOVEMENT: 0.128, COMPONENT_EDA: 17.7, COMPONENT_PULSE: 0.675,
                    COMPONENT_PULSE_QUALITY: 3.07},
        measured="2026-10-28, Apple M4 Pro: a sample of EmbracePlus recordings",
        checked="not yet checked against a full build. The current pulse correction (Kubios) "
                "made pulse about three times as costly",
    ),
    "axivity": Rates(
        per_recording_s=0.0,
        per_unit_s={COMPONENT_MOVEMENT: 0.101},
        measured="2026-10-27, Apple M4 Pro: a small set of Axivity recordings",
        checked="a build of the same recordings from the dashboard came within 4 % of the model",
    ),
}

#: The computer the rates were measured on, as the page says it.
MEASURED_ON: str = "a recent, fast laptop (Apple M4 Pro)"

#: What a build's estimate says about every other computer: the rates were
#: measured on a fast one, and a laptop on battery slows down further.
ELSEWHERE_WORDS: str = ("On other computers it may take several times longer, and longer still on "
                        "battery, so plug the computer in.")


@dataclasses.dataclass(frozen=True)
class BuildEstimate:
    """How long a build will take, and what it was worked out from.

    Attributes
    ----------
    seconds : float
        The estimate for the settings given.
    movement_only_seconds : float
        The same build with movement alone, for comparison.
    n_recordings : int
    n_participants : int or None
        ``None`` where some recording's person is not known (on an E4 vendor
        export, keyed by export code, one no participants row names).
    """

    seconds: float
    movement_only_seconds: float
    n_recordings: int
    n_participants: int | None


def components_for(values: t.Mapping[str, t.Any]) -> tuple[str, ...]:
    """The components a build with these settings runs.

    ``sensors`` absent means a pathway with movement only (Axivity);
    ``no_bvp_quality`` drops the pulse-quality pass.
    """
    sensors = set(values.get("sensors") or ("accelerometer",))
    out = [c for c in COMPONENTS if COMPONENT_SENSOR[c] in sensors]
    if values.get("no_bvp_quality") and COMPONENT_PULSE_QUALITY in out:
        out.remove(COMPONENT_PULSE_QUALITY)
    return tuple(out)


def seconds_for(sizes: pd.DataFrame, rates: Rates, components: t.Iterable[str]) -> float:
    """The modelled seconds for ``sizes`` with ``components`` run."""
    total = rates.per_recording_s * len(sizes)
    for component in components:
        if component in sizes.columns:
            total += rates.per_unit_s.get(component, 0.0) * float(sizes[component].sum())
    return total


def estimate_build(sizes: pd.DataFrame, pathway: str, values: t.Mapping[str, t.Any]) -> BuildEstimate | None:
    """How long building ``sizes``' recordings will take with ``values``, or ``None`` when unmeasured.

    Parameters
    ----------
    sizes : pandas.DataFrame
        :func:`recording_sizes` for the root.
    pathway : str
    values : mapping
        The pane's settings by ``dest``: ``sensors``, ``no_bvp_quality``, and
        ``participants`` (only those people's recordings).
    """
    rates = BUILD_RATES.get(pathway)
    if rates is None:
        return None
    sizes = chosen_sizes(sizes, values)
    n_people = int(sizes["participant_id"].nunique()) if sizes["participant_id"].notna().all() else None
    return BuildEstimate(
        seconds=seconds_for(sizes, rates, components_for(values)),
        movement_only_seconds=seconds_for(sizes, rates, (COMPONENT_MOVEMENT,)),
        n_recordings=len(sizes),
        n_participants=n_people,
    )


def scheduled_build_seconds(sizes: pd.DataFrame, pathway: str, values: t.Mapping[str, t.Any], *, workers: int,
                            budget_bytes: float | None) -> float | None:
    """How long the build will take with ``workers`` at once, waits included: each participant's time from the
    rates, in plan order (the participants sorted, as ``canonical.plan_shards`` orders them), replayed under the
    build's own rule (``build_cost.scheduled_seconds``) with each one's estimated memory and ``budget_bytes``, the
    memory the build will have. ``None`` where the pathway has no rates."""
    rates = BUILD_RATES.get(pathway)
    chosen = chosen_sizes(sizes, values)
    if rates is None or chosen.empty:
        return None
    person = chosen["participant_id"].where(chosen["participant_id"].notna(), chosen["recording"])
    components = components_for(values)
    seconds = {str(p): seconds_for(group, rates, components) for p, group in chosen.groupby(person)}
    memory = memory_by_participant(sizes, pathway, values)
    order = sorted(seconds)
    needs = [float(memory.get(p, memory.max())) if memory is not None else 0.0 for p in order]
    return scheduled_seconds([seconds[p] for p in order], needs, workers=workers,
                             budget_bytes=budget_bytes if memory is not None else None)


def duration_words(seconds: float) -> str:
    """A duration as a reader says it, rounded as far as an estimate deserves.

    ``40`` is "under a minute", ``400`` "about 7 minutes", ``5400`` "about 1½ hours".
    """
    if seconds < 60:
        return "under a minute"
    minutes = seconds / 60
    if minutes < 55:
        n = max(1, round(minutes))
        return f"about {n} minute" + ("" if n == 1 else "s")
    hours = round(minutes / 30) / 2
    whole, half = int(hours), hours % 1 >= 0.5
    text = (f"{whole}½" if half else f"{whole}") if whole else "½"
    return f"about {text} hour" + ("" if hours == 1 else "s")


def estimate_words(estimate: BuildEstimate | None, pathway: str, *, workers: int = 1,
                   seconds: float | None = None) -> str:
    """The estimate as the page says it, above the button that starts the build: for ``workers`` participants
    computed at once, the rates having been measured one at a time. ``seconds``, where given, is the build's time
    with its waits (:func:`scheduled_build_seconds`); else the time is shared out evenly (``views.effort.faster``)."""
    if estimate is None:
        return "RISE UP has no time estimate for this format yet."
    from riseup.viz.views.effort import faster

    people = estimate.n_participants or estimate.n_recordings
    seconds = faster(estimate.seconds, workers, people) if seconds is None else seconds
    whom = f" from {plural(estimate.n_participants, 'person', 'people')}" if estimate.n_participants else ""
    text = (f"**Time:** {duration_words(seconds)} for {plural(estimate.n_recordings, 'recording')}{whom}, "
            f"as timed on {MEASURED_ON}. {ELSEWHERE_WORDS}")
    if estimate.seconds > 1.5 * estimate.movement_only_seconds:
        text += f" Movement alone would take {duration_words(faster(estimate.movement_only_seconds, workers, people))}."
    # The Preprocess view's rule, imported here so that this module stays light to import.
    from riseup.viz.views.preprocess import ETA_MIN_BATCHES

    return (text + f" Once the build has written {plural(ETA_MIN_BATCHES, 'batch', 'batches')}, the time left is "
                   "worked out from its own pace.")


def values_from_argv(parser, argv: t.Sequence[str]) -> dict[str, t.Any]:
    """A run's settings by ``dest``, as :func:`estimate_build` takes them, from its recorded command."""
    known, _ = parser.parse_known_args(list(argv))
    return vars(known)


__all__ = [
    "BUILD_RATES",
    "BuildEstimate",
    "COMPONENTS",
    "ELSEWHERE_WORDS",
    "MEASURED_ON",
    "Rates",
    "UNITS",
    "components_for",
    "duration_words",
    "estimate_build",
    "estimate_words",
    "recording_sizes",
    "scheduled_build_seconds",
    "seconds_for",
    "values_from_argv",
    "within_gate",
]
