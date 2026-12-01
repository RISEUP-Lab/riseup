"""How far a running job has come, read from the lines it printed, and said in one line. **Pure.**

Every runner the app launches draws one main progress bar (``tqdm``) over the units of its work: an experiment's
model rounds, a novelty experiment's models, a demo's people. The page follows a run by the last lines of its output,
every redraw of a bar kept as a line of its own (``dashboard.jobs.tail`` with ``redraws=True``: a warning printed
after a redraw on the same line would otherwise hide the bar's latest state), and this reads the main bar's latest
state from them, so the page can draw one bar of its own and keep the runner's text folded away
(``dashboard.pane.run_details``).

Around the main count a runner has steps of its own, each with a short-lived bar: an experiment reads the dataset
before its first model round and scores the results after its last (:data:`STAGES`). While one of those is the
latest bar, before the main count has started or once it is complete, the page names it beside the count; the
runner's other inner bars (a recording being read, a round's parts) come and go under the main one and are never
taken for it, so the page's bar does not jump back to zero between rounds.

A bar line reads ``<label>:  67%|######6   | 12/18 [00:05<00:02]`` (tqdm's format; a rate may follow the time left,
and a line the runner printed may follow the bar on the same line, since both write to the same file). A bar is read
only once its line is written up to the time left, so a line caught half written is never misread (``4/1`` for
``4/12``). The time left is tqdm's own estimate from the pace so far, ``?`` until it has one.
"""

from __future__ import annotations

import dataclasses
import datetime as _dt
import re
import typing as t

from riseup.viz.views import build_estimate
from riseup.viz.views import machine

#: Each runner's main bar, by its label as the runner prints it, and what the page calls its units. The label of an
#: experiment's bar is ``machine.PROGRESS_LABEL`` (``models.experiment.PROGRESS_LABEL``, held equal by a test); a
#: foundation model's reading prints one bar per set, ``embed <model>``.
MAIN_BARS: tuple[tuple[str, str], ...] = (
    (re.escape(machine.PROGRESS_LABEL), "model rounds"),  # riseup.run.experiment, supervised and clustering
    (r"rungs", "models"),  # riseup.run.experiment, a novelty experiment
    (r"applications", "applications"),  # riseup.run.experiment, a kept model applied
    (r"embed \S+", "parts of the windows read"),  # riseup.run.embed
    (r"integrated gradients", "batches explained"),  # riseup.run.explain, a network
    (r"Demo people", "people made"),  # riseup.run.demo, longitudinal and episodic
    (r"Making E4 recordings", "recordings made"),  # riseup.run.demo, sessions
)

#: The steps a runner takes before its main count starts or after it is complete, by their bars' labels, as the
#: page names them: reading the dataset's coverage (``io.canonical``) and scoring each reading of the results
#: (``analysis.experiment``, ``evaluate · <reading>``). A label in neither list is an inner bar, never shown.
STAGES: tuple[tuple[str, str], ...] = (
    (r"Reading coverage shards", "reading the dataset"),
    (r"evaluate · .+", "scoring the results"),
)

#: The line beside the time a run started before any bar has counted anything.
STARTING_WORDS: str = "getting started"

_BAR = re.compile(
    r"(?P<label>[^\r\n|:]+?):\s*(?P<percent>\d+)%\|[^|]*\|\s*(?P<done>\d+)/(?P<total>\d+)"
    r"\s*\[(?P<elapsed>[\d:]+)<(?P<left>[\d:]+|\?)"
)


@dataclasses.dataclass(frozen=True)
class Count:
    """One bar's latest state: ``n_done`` of ``n_total``, called ``words`` on the page (a main bar's units, a
    stage's name), and the time left by the runner's own estimate (``None`` where it has none yet)."""

    words: str
    n_done: int
    n_total: int
    seconds_left: float | None

    @property
    def complete(self) -> bool:
        return self.n_done >= self.n_total

    @property
    def fraction(self) -> float:
        """How far it has come, 0 to 1."""
        return 0.0 if self.n_total <= 0 else min(1.0, max(0.0, self.n_done / self.n_total))


@dataclasses.dataclass(frozen=True)
class RunProgress:
    """How far a run has come: its main count (``None`` before it has printed one) and the step it is taking outside
    it, if any (:data:`STAGES`: before the main count starts, or once it is complete)."""

    main: Count | None
    stage: Count | None = None

    @property
    def fraction(self) -> float | None:
        """How full the page's bar is: the main count's share; ``None`` (the waiting mark) before it starts."""
        return None if self.main is None else self.main.fraction


def _named(label: str, table: tuple[tuple[str, str], ...]) -> str | None:
    """What the page calls the bar labelled ``label`` in ``table``; ``None`` where it is not there. The label may
    carry the end of something printed before the bar on the same line, so it is matched at its end, after a space."""
    label = label.strip()
    for pattern, words in table:
        if re.search(rf"(?:^|\s)(?:{pattern})$", label):
            return words
    return None


def _seconds(clock: str | None) -> float | None:
    """``"02:13"`` or ``"1:02:13"`` as seconds; ``None`` for ``"?"`` or nothing."""
    if not clock or clock == "?":
        return None
    seconds = 0.0
    for part in clock.split(":"):
        if not part.isdigit():
            return None
        seconds = seconds * 60 + int(part)
    return seconds


def _count(match: re.Match, words: str) -> Count:
    return Count(words=words, n_done=int(match["done"]), n_total=int(match["total"]),
                 seconds_left=_seconds(match["left"]))


def read_progress(lines: t.Sequence[str]) -> RunProgress:
    """How far the run whose last output is ``lines`` (oldest first, every redraw a line) has come."""
    stage: Count | None = None
    for line in reversed(lines):
        for match in reversed(list(_BAR.finditer(line))):
            units = _named(match["label"], MAIN_BARS)
            if units is not None:
                main = _count(match, units)
                # A stage seen after the main bar's latest state counts only around the count, never inside it.
                return RunProgress(main=main, stage=stage if main.complete else None)
            name = _named(match["label"], STAGES)
            if name is not None and stage is None:
                stage = _count(match, name)
    return RunProgress(main=None, stage=stage)


def running_words(started: _dt.datetime, progress: RunProgress) -> str:
    """The line over a running job's bar: when it started (on the computer's clock), how many of its main units are
    done, the step it is taking around them, and the time left where the runner has an estimate.

    ``Running since 14:02 · 12 of 18 model rounds · about 2 minutes left``; once the count is complete,
    ``Running since 14:02 · 18 of 18 model rounds · now scoring the results, 1 of 3 · about 1 minute left``; and before
    it starts, ``Running since 14:02 · reading the dataset, 2 of 6``, or :data:`STARTING_WORDS`."""
    parts = [f"Running since {started.astimezone():%H:%M}"]
    main, stage = progress.main, progress.stage
    if main is not None:
        parts.append(f"{main.n_done} of {main.n_total} {main.words}")
    if stage is not None:
        parts.append(("now " if main is not None else "") + f"{stage.words}, {stage.n_done} of {stage.n_total}")
    elif main is None:
        parts.append(STARTING_WORDS)
    # The time left is the run's only where it is the main count's, or a stage's once the count is complete (the run's
    # last step); a stage before the count starts says nothing of the run's time.
    timed = stage if (main is not None and main.complete) else main
    if timed is not None and timed.seconds_left is not None and not timed.complete:
        parts.append(f"{build_estimate.duration_words(timed.seconds_left)} left")
    return " · ".join(parts)


__all__ = ["Count", "MAIN_BARS", "RunProgress", "STAGES", "STARTING_WORDS", "read_progress", "running_words"]
