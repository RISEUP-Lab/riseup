"""Make a demo dataset: the kinds in a reader's words, where to make one, the command, and how it ended. **Pure.**

RISE UP makes three practice datasets of invented people on the reader's own computer, with
``python -m riseup.run.demo``: one shaped like a long wristband study, for modelling; one like an
Empatica E4 study with a short recording at each of four visits, already processed, for modelling a
study of visits; and one like a short E4 study as the device's own files, for processing. The
Dataset tab offers them before a dataset is open, and in a folder that holds none, on a computer the
reader is sitting at only: never on a governed platform (a convenience keyed on the machine,
``workbench.on_workbench``), and never into a bucket, which the runner refuses too (synthetic data
stay out of governed storage).

**The dashboard imports nothing from the demo generators** (``riseup.demo``, which only its runner
imports): it launches the runner as a process, as every long job is launched. So each kind's size
on disk and time to make are said here, in :data:`KIND_WORDS`, and ``tests/viz/test_demo_view.py``
holds them to the generators' own ``estimate()`` wherever the generators are installed.
"""

from __future__ import annotations

import dataclasses
import os
import pathlib
import typing as t

from riseup.preprocessing.io import paths
from riseup.run import _entry
from riseup.viz.views import build_estimate
from riseup.viz.views import machine as machine_view
from riseup.viz.words import size_words

#: The runner a demo is made with: ``python -m riseup.run.demo``.
RUNNER: str = "demo"

#: The start of every folder name this page suggests, ``riseup-demo-<kind>``: the names the demo's
#: documentation gives, so a demo made from the page is named as one made from it.
FOLDER_PREFIX: str = "riseup-demo-"


@dataclasses.dataclass(frozen=True)
class Kind:
    """One kind of demo dataset, as the page says it.

    Attributes
    ----------
    key : str
        The runner's ``--kind``.
    title : str
        What it is and what it is for, in a few words.
    words : str
        What it holds, and what to do with it.
    n_participants : int
        How many invented people it has by default (the runner's ``--participants`` default).
    disk_bytes : int
        Its size on disk, as the generator estimates it.
    make_seconds : float
        The time to make it on :data:`riseup.viz.views.build_estimate.MEASURED_ON`.
    process_seconds : tuple of (str, float)
        For a kind made of recordings, the time to process it, per scope (``movement alone``, ...),
        on the same computer; empty for a kind delivered as canonical tables.
    """

    key: str
    title: str
    words: str
    n_participants: int
    disk_bytes: int
    make_seconds: float
    process_seconds: tuple[tuple[str, float], ...] = ()


#: The three kinds, in the order the page offers them: the two modelling demos first.
#:
#: The sizes and times are each generator's own ``estimate()`` at its default size (on disk, to make, and for
#: recordings the E4 pathway's time to process them), measured on the computer they were timed on; a test holds
#: them to it.
KIND_WORDS: dict[str, Kind] = {
    "longitudinal": Kind(
        key="longitudinal",
        title="A long study, for modelling",
        words=(
            "120 invented people, half cases and half controls, wearing a wristband for 24 weeks, with a visit "
            "every four weeks. Hourly steps and heart rate, nights and days, already as canonical tables: ready "
            "to explore at once, and to model, with a classification (cases against controls), a regression "
            "(a symptom score at each visit) and a clustering (a hidden activity level)."
        ),
        n_participants=120,
        disk_bytes=2_771_000,
        make_seconds=11.0,
    ),
    "episodic": Kind(
        key="episodic",
        title="Short visits, for modelling",
        words=(
            "80 invented people, half cases and half controls, each wearing an Empatica E4-like wristband for "
            "41 hours at four visits a month apart. Movement, heart rate, skin temperature and skin conductance "
            "each minute, nights and days, already as canonical tables: ready to explore at once, and to model, "
            "with a classification (cases against controls, or a visit in an episode against a well one), a "
            "regression (a symptom score at each visit) and a clustering (a hidden activity level)."
        ),
        n_participants=80,
        disk_bytes=15_689_000,
        make_seconds=10.3,
    ),
    "sessions": Kind(
        key="sessions",
        title="A short study, for processing",
        words=(
            "8 invented people, each wearing an Empatica E4 for 41 hours, saved as the device's own files "
            "(movement, skin temperature, skin conductance and pulse). For trying the processing on the "
            "**Preprocess** tab and exploring what comes out; not for modelling, since eight people with one "
            "recording each are too few. Processing all four signals needs the `e4` extra."
        ),
        n_participants=8,
        disk_bytes=883_960_000,
        make_seconds=12.8,
        process_seconds=(  # estimate()["build_seconds"]: "accelerometer", then "all"
            ("movement alone", 22.4),
            ("all four signals", 768.0),
        ),
    ),
}

#: Said once, above the kinds: what a demo dataset is, before anything about one.
INVENTED_WORDS: str = (
    "No data of your own at hand? RISE UP can make a practice dataset on this computer. **Everything in it is "
    "invented**: nobody's data. The differences between its groups were planted on purpose, at a stated size, "
    "and have **no clinical meaning**."
)

#: Under the folder box: what the folder must be.
FOLDER_HELP: str = (
    "A new folder, or an empty one: RISE UP makes a demo dataset only where there is nothing to overwrite. To "
    "make one again, delete its folder first."
)

#: Said once a demo dataset is being made: it carries on without the page.
RUNNING_WORDS: str = "You can close this page; the demo dataset carries on being made."

#: What the reader is told when they stop a demo part-way.
STOPPING_WORDS: str = "Stopping… A demo stopped part-way is not usable: delete its folder before making it again."


def kinds() -> tuple[str, ...]:
    """The runner's ``--kind`` choices, in the order the page offers them."""
    return tuple(KIND_WORDS)


def _kind(kind: str) -> Kind:
    try:
        return KIND_WORDS[kind]
    except KeyError:
        raise ValueError(f"no demo dataset of kind {kind!r}: the kinds are {', '.join(KIND_WORDS)}") from None


def title(kind: str) -> str:
    """The kind's title, for the choice between them."""
    return _kind(kind).title


def size_and_time_words(kind: str) -> str:
    """The kind's size on disk and the time to make it (and, for recordings, to process them), as a sentence."""
    entry = _kind(kind)
    size = size_words(entry.disk_bytes, about=True)
    text = f"{size[:1].upper()}{size[1:]} on disk, and {build_estimate.duration_words(entry.make_seconds)} to make"
    if entry.process_seconds:
        text += "; processing it then takes " + ", or ".join(
            f"{build_estimate.duration_words(seconds)} for {scope}" for scope, seconds in entry.process_seconds)
    return f"{text}. Timed on {build_estimate.MEASURED_ON}."


def caption(kind: str) -> str:
    """Everything the page says under a kind's title: what it holds, then its size and time."""
    return f"{_kind(kind).words} {size_and_time_words(kind)}"


def offered(opened: str | None, *, on_workbench: bool) -> bool:
    """Whether the page offers to make a demo dataset.

    Not on a governed platform (``on_workbench``, a convenience keyed on the machine), and not
    beside a dataset opened from a bucket: a demo is made on the reader's own computer. ``opened``
    is the folder open on the page, ``None`` when none is.
    """
    if on_workbench:
        return False
    return opened is None or not paths.is_remote(opened)


def suggested_folder(kind: str, *, opened: str | None, opened_holds_nothing: bool, home: str) -> str:
    """Where the page suggests making a demo of ``kind``.

    The folder open on the page when it holds nothing at all (``opened_holds_nothing``), since the
    reader chose it; a ``riseup-demo-<kind>`` folder inside it when it holds something; and, with
    nothing open, a ``riseup-demo-<kind>`` folder in ``home``, the reader's home folder.
    """
    name = FOLDER_PREFIX + _kind(kind).key
    if opened is not None:
        return opened if opened_holds_nothing else str(pathlib.Path(opened) / name)
    return str(pathlib.Path(home) / name)


def typed_folder(text: str) -> str:
    """The folder a reader typed, as the runner will read it: ``paths.typed_path``'s cleaning, then a leading ``~``
    expanded to their home folder (as a shell would, and as ``riseup.run.demo`` does with ``--data-root``)."""
    return os.path.expanduser(paths.typed_path(text))


def folder_problem(folder: str) -> str | None:
    """What is wrong with ``folder`` as the place to make a demo, or ``None``.

    An empty box names nothing; a bucket's address is refused, since a demo is made on this
    computer. Whether the folder is empty is the runner's to check: it refuses one that is not,
    and says why.
    """
    if not folder.strip():
        return "Type the folder to make the demo dataset in."
    if paths.is_remote(folder):
        return ("A demo dataset is made on this computer only: type a folder on it, not an address in "
                "cloud storage.")
    return None


def demo_argv(path: str | pathlib.Path, kind: str) -> list[str]:
    """The runner's arguments that make a demo of ``kind`` at ``path``, with every other setting its default."""
    return ["--data-root", str(path), "--kind", _kind(kind).key]


def button_label(kind: str) -> str:
    """The button that makes a demo of ``kind``."""
    return f"Make the {_kind(kind).key} demo"


@dataclasses.dataclass(frozen=True)
class Outcome:
    """How the last demo the page started ended, as the page says it.

    Attributes
    ----------
    level : str
        ``"success"``, ``"info"``, ``"warning"`` or ``"error"``: how the page presents it.
    words : str
    can_open : bool
        Whether the folder now holds a finished demo, so the page offers to open it.
    show_output : bool
        Whether the run's last lines are worth showing: its own account of a refusal or an error.
    """

    level: str
    words: str
    can_open: bool
    show_output: bool


def outcome(folder: str, recorded: t.Mapping[str, t.Any] | None, *, folder_exists: bool) -> Outcome | None:
    """How a demo run ended, from the outcome the runner recorded (``None``: it recorded none).

    ``None`` when the run made a demo that is no longer there (``folder_exists`` false: the reader
    deleted it since), so there is nothing to say and the page offers to make one again.

    The runner's exit codes (``riseup.run.demo``): 0 made; 1 refused (the folder holds something
    other than this demo), or an error; 2 bad arguments; 3 the folder already holds this demo
    (``_entry.EXIT_ALREADY_COMPLETE``); 4 another run is writing the folder; out of memory; stopped.
    A demo stopped or failed part-way is not usable and is made again into an empty folder, so
    every ending but 0 and 3 says to delete the folder or choose another.
    """
    if recorded is None:
        return Outcome("warning", f"Making the demo dataset ended without reporting how. "
                       f"{machine_view.NO_OUTCOME_CAUSES} Delete `{folder}` and make it again.", False, True)
    if recorded.get(_entry.OUT_OF_MEMORY_KEY):
        return Outcome("error", f"Making the demo dataset stopped: {machine_view.OUT_OF_MEMORY} Close other "
                       f"programs, delete `{folder}` and make it again.", False, True)
    code = recorded.get("exit_code")
    if code in (0, _entry.EXIT_ALREADY_COMPLETE) and not folder_exists:
        return None
    if code == 0:
        return Outcome("success", f"The demo dataset is ready in `{folder}`.", True, False)
    if code == _entry.EXIT_ALREADY_COMPLETE:
        return Outcome("info", f"`{folder}` already holds this demo dataset, so nothing was written.", True, False)
    if code == _entry.EXIT_STOPPED:
        return Outcome("info", f"Stopped part-way. Delete `{folder}` before making the demo dataset again.",
                       False, False)
    if code == _entry.EXIT_RUN_IN_PROGRESS:
        return Outcome("warning", f"Not made: another run was writing `{folder}`.", False, False)
    if code == 1:
        # Most often a folder that is not empty (another demo, one stopped part-way, anything else); the runner's
        # own words say which, so they are shown rather than guessed at.
        return Outcome("error", f"Not made in `{folder}`. A demo dataset is made only in a new or empty folder: "
                       "choose another, or delete this one. RISE UP said:", False, True)
    return Outcome("error", "Making the demo dataset stopped with an error, and said:", False, True)


__all__ = [
    "FOLDER_HELP",
    "FOLDER_PREFIX",
    "INVENTED_WORDS",
    "KIND_WORDS",
    "Kind",
    "Outcome",
    "RUNNER",
    "RUNNING_WORDS",
    "STOPPING_WORDS",
    "button_label",
    "caption",
    "demo_argv",
    "folder_problem",
    "kinds",
    "offered",
    "outcome",
    "size_and_time_words",
    "suggested_folder",
    "title",
    "typed_folder",
]
