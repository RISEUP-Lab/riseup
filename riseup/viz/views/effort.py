"""How hard the computer works on a preprocessing step, said as an effort level rather than in processor cores.
**Pure.**

A reader who does not code has no reason to know how many cores their computer has, or how much memory one
participant's processing holds. So the Preprocess tab offers three levels (:data:`EFFORT_LEVELS`), each a fixed
number of participants worked on at once (:data:`EFFORT_WORKERS`: 1, 2 and 4), which the runner receives as
``--workers``:

- *Low*: one at a time, as every runner does by default;
- *Medium*: up to two at once, the page's default;
- *High*: up to four at once.

Fixed numbers, so a level means the same on every computer; past four, a laptop gains little and gets hot. A level
needing more processor cores than the computer has is greyed out, with the reason (:func:`levels`).

**Memory is the build's to manage, not the level's.** Each participant's peak is estimated from their files
(``build_cost.memory_by_participant``), and the build starts the next participant only when it fits beside those
running in the memory free when it started (``build_cost.admits``): up to the level's count at once, fewer beside the
largest recordings, always in the same order. So every level is safe to choose, and the page says what it comes to:
the quick look at the recordings (:func:`sizes_words`), the memory free now, which the page reads each time it is
drawn and asks the reader to raise by closing programs (:func:`free_memory_words`), and how long the build will take
with the waits (``build_estimate.scheduled_build_seconds``). Where even the largest participant alone would not fit,
:func:`low_warning` says so.

The count changes only the speed: the tables are the same bytes whatever it is (``io/batch_run``), so a build
started at one level may be resumed at another.
"""

from __future__ import annotations

import dataclasses
import typing as t

from riseup.viz.views import build_estimate as be
from riseup.viz.words import plural, size_words

#: The name of the choice, above its three buttons.
EFFORT_QUESTION: str = "Effort level"

LOW: str = "Low"
MEDIUM: str = "Medium"
HIGH: str = "High"

#: The levels, from the lightest to the heaviest: the buttons, left to right.
EFFORT_LEVELS: tuple[str, ...] = (LOW, MEDIUM, HIGH)

#: Participants (files, when indexing) worked on at once at each level: the runner's ``--workers``.
EFFORT_WORKERS: dict[str, int] = {LOW: 1, MEDIUM: 2, HIGH: 4}

#: The level the page starts at, where the computer has room for it (else :data:`LOW`).
DEFAULT_EFFORT: str = MEDIUM

#: What each level means for the reader, said under the buttons.
EFFORT_WORDS: dict[str, str] = {
    LOW: "One at a time. The computer stays free for your other work, and the step takes longest.",
    MEDIUM: "Up to two at a time, about twice as fast. You can keep working while it runs.",
    HIGH: "Up to four at a time, the fastest. The computer may feel slow, and its fan may be loud, until the step "
          "finishes.",
}

#: The runners whose ``--workers`` the levels set: the raw-sensor store builds and EmbracePlus's index step.
EFFORT_RUNNERS: frozenset[str] = frozenset({"axivity", "e4", "eplus", "eplus_materialize"})

#: What a runner's workers each take on, as the page names it: a participant, but a file for the index step.
UNITS: dict[str, str] = {"eplus_materialize": "file"}

#: Said under the levels where the build manages its memory (:func:`levels`' docstring).
MEMORY_MANAGED: str = ("RISE UP starts each one only when it fits in the free memory, so fewer run at once beside the "
                       "largest recordings.")

#: Said where the format's memory has not been measured: the build then runs the level's count whatever their size.
MEMORY_NOT_MEASURED: str = ("RISE UP has not yet measured how much memory this format needs, so it cannot fit the "
                            "number at once to the memory free: choose Low if the computer is short of memory.")


@dataclasses.dataclass(frozen=True)
class Level:
    """One effort level on this computer.

    Attributes
    ----------
    level : str
        One of :data:`EFFORT_LEVELS`.
    workers : int
        Its ``--workers``.
    available : bool
        Whether the computer has room for it now. :data:`LOW` always has.
    why_not : str or None
        Why it is greyed out, in the reader's words; ``None`` when it is not.
    """

    level: str
    workers: int
    available: bool
    why_not: str | None


def levels(runner: str, *, cores: int | None) -> list[Level]:
    """Every level for ``runner`` on a computer with ``cores`` (``None`` where they cannot be read, greying nothing).

    Only the cores can grey a level out: the build fits the number at once to the memory itself.
    """
    out = []
    for level in EFFORT_LEVELS:
        workers = EFFORT_WORKERS[level]
        why_not = None
        if workers > 1 and cores is not None and workers > cores:
            why_not = f"This computer has {plural(cores, 'processor core')} for the app."
        out.append(Level(level=level, workers=workers, available=why_not is None, why_not=why_not))
    return out


def sizes_words(participant_bytes: t.Sequence[float], runner: str) -> str:
    """The quick look at the recordings, in a line: how many, and how much memory the largest and smallest need."""
    unit = UNITS.get(runner, "participant")
    found = sorted((float(b) for b in participant_bytes), reverse=True)
    if len(found) == 1:
        return f"One {unit} to process, needing about {size_words(found[0])} of memory."
    return (f"{plural(len(found), unit)} to process. The largest needs about {size_words(found[0])} of memory, "
            f"the smallest about {size_words(found[-1])}.")


def free_memory_words(free_memory_bytes: int | None, total_memory_bytes: int | None) -> str:
    """The free memory now, and what to do to have more."""
    advice = ("Close the programs you don't need: the more memory is free, the more RISE UP can work on at once, "
              "then check again.")
    if free_memory_bytes is None:
        return "RISE UP cannot read how much memory is free on this computer."
    of = f" of {size_words(total_memory_bytes)}" if total_memory_bytes else ""
    return f"**Free memory now:** {size_words(free_memory_bytes)}{of}. {advice}"


def low_warning(participant_bytes: t.Sequence[float] | None, free_memory_bytes: int | None, runner: str) -> str | None:
    """A warning where even the largest participant, alone, needs more than the memory free now; else ``None``."""
    if participant_bytes is None or len(participant_bytes) == 0 or free_memory_bytes is None:
        return None
    largest = max(float(b) for b in participant_bytes)
    if largest + be.COORDINATOR_BYTES <= free_memory_bytes:
        return None
    unit = UNITS.get(runner, "participant")
    return (f"The largest {unit} needs about {size_words(largest)} of memory, more than the "
            f"{size_words(free_memory_bytes)} free now. Close other programs first: if the computer runs out of "
            "memory the step stops, and starting it again resumes where it stopped.")


def chosen_level(choices: t.Sequence[Level], wanted: str | None) -> Level:
    """The level the page uses: ``wanted`` where the computer has room for it, else :data:`DEFAULT_EFFORT` where it
    has, else the heaviest one it has room for (at least :data:`LOW`)."""
    available = [c for c in choices if c.available]
    by_name = {c.level: c for c in available}
    if wanted in by_name:
        return by_name[wanted]
    if DEFAULT_EFFORT in by_name:
        return by_name[DEFAULT_EFFORT]
    return available[-1] if available else next(c for c in choices if c.level == LOW)


def effort_detail(chosen: Level, runner: str, n_participants: int | None = None) -> str:
    """The small print under the buttons: how many at once, and fewer where there are fewer to process."""
    unit = UNITS.get(runner, "participant")
    if chosen.workers == 1:
        return f"Works on one {unit} at a time."
    text = f"Works on up to {plural(chosen.workers, unit)} at once."
    if n_participants is not None and n_participants < chosen.workers:
        text += f" There {'is' if n_participants == 1 else 'are'} only {plural(n_participants, unit)} to process."
    return text


def with_workers(argv: t.Sequence[str], workers: int) -> list[str]:
    """``argv`` with ``--workers`` set to ``workers``, replacing a value it already holds (a resumed command's)."""
    out: list[str] = []
    skip = False
    for i, arg in enumerate(argv):
        if skip:
            skip = False
            continue
        if arg == "--workers":
            skip = i + 1 < len(argv)
            continue
        if arg.startswith("--workers="):
            continue
        out.append(arg)
    return [*out, "--workers", str(int(workers))]


def faster(seconds: float, workers: int, n_participants: int | None = None) -> float:
    """A one-at-a-time estimate of ``seconds`` with ``workers`` worked on at once, never more than there are."""
    n = workers if n_participants is None else min(workers, max(1, n_participants))
    return seconds / max(1, n)


__all__ = [
    "DEFAULT_EFFORT",
    "EFFORT_LEVELS",
    "EFFORT_QUESTION",
    "EFFORT_RUNNERS",
    "EFFORT_WORDS",
    "EFFORT_WORKERS",
    "HIGH",
    "LOW",
    "MEDIUM",
    "MEMORY_MANAGED",
    "MEMORY_NOT_MEASURED",
    "UNITS",
    "Level",
    "chosen_level",
    "effort_detail",
    "faster",
    "free_memory_words",
    "levels",
    "low_warning",
    "sizes_words",
    "with_workers",
]
