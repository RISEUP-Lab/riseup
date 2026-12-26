"""What the Study design, Models and Results tabs share: a command shown and checked, a short step launched, a term
explained, and the reader's choices carried from one tab to the next; and a long job followed while it runs (the
Dataset tab's demo datasets).

**It renders; it decides nothing.** A command is composed by :mod:`riseup.viz.views.model` and checked by the
runner's own ``get_args`` (:func:`invalid`) and ``--dry-run``; a step is started, waited for and recorded by :mod:`riseup.dashboard.jobs`,
as on the Preprocess tab; the runner refuses what it refuses, in its own words.

**A governed dataset gets the command, never a launch** (``guards.is_governed_root``): every
button that writes on the dataset is drawn through :func:`governed_or` or refused by :func:`run_short`, so a
label file, a split or an experiment on a ``gs://`` root is started by its owner from a terminal.

**A tab's choices outlast a visit to another tab** (:func:`keep`; the Preprocess tab's forms keep theirs by it too).
Streamlit forgets the value a widget gave at the end of any run that does not draw it, and the tabs are lazy (only
the open tab's body runs), so a reader who designed a study on Study design, looked at Models and came back would
find the form empty. A tab names each widget that holds a choice through :func:`choice` and calls :func:`keep` before it draws
one; a button's key is never named so (Streamlit refuses to set a button's value, and a click is not a choice to
carry), nor is a value the tab stores itself (a composed spec, a check's answer).

**Every kept value reaches the browser, and only the latest one** (:func:`keep`). Streamlit tells the browser a
widget's value only when that value was set during the run that draws it (``SessionState.register_widget``:
``is_new_state_value``); a widget drawn on a value Streamlit kept from an earlier run shows its default in the
browser instead, and the next rerun sends that default back. And a value set before any widget of its key was drawn
in the session (:func:`put`: a saved experiment opened into both tabs, from a button's callback, before the other
tab drew a widget for it) is held under the bare key itself, which Streamlit never drops: its end-of-run cleanup
drops only the entries under a widget's id, and keeps the key's mapping to that id. Once the widget has been drawn
and left, the session reads that stale value again, over whatever the reader chose since. So at the start of each
run of its tab :func:`keep` copies each choice's current value, deletes the key whole (the bare value, the widget's
entries and the mapping: ``SessionState.__delitem__``), and sets it again: the widget drawn in that run tells the
browser the reader's latest value, and nothing older can come back after it is left.
"""

from __future__ import annotations

import contextlib
import importlib
import io
import typing as t

import streamlit as st

from riseup.dashboard import cache
from riseup.dashboard import guards
from riseup.dashboard import jobs
from riseup.dashboard import state
from riseup.dashboard import style
from riseup.dashboard.tabs import preprocess as tables_pane
from riseup.run import _entry
from riseup.viz.views import machine as machine_view
from riseup.viz.views import model as model_view
from riseup.viz.views import preprocess as pp
from riseup.viz.views import run_progress

__all__ = [
    "CHECK_TIMEOUT",
    "GOVERNED_WORDS",
    "MEMORY_NEXT_STEP",
    "SHORT_RUN_WAIT",
    "check",
    "checked",
    "choice",
    "choices",
    "follow",
    "forget",
    "governed_or",
    "is_live",
    "keep",
    "last_outcome",
    "put",
    "refusal",
    "run_short",
    "show_command",
    "start",
    "term",
    "wrote",
]

#: How long a dry run may take before the page gives up on it (seconds).
CHECK_TIMEOUT: float = 600.0

#: How long the page waits for a step known to take seconds (a label file, a split) before showing its outcome.
SHORT_RUN_WAIT: float = 120.0


def _registry(prefix: str) -> str:
    return f"{prefix}::choices"


def _store(prefix: str) -> str:
    return f"{prefix}::kept"


def choice(prefix: str, key: str) -> str:
    """Name ``key`` as a widget holding one of the reader's choices on the tab of ``prefix``, and return it."""
    st.session_state.setdefault(_registry(prefix), set()).add(key)
    return key


def start(prefix: str, key: str, value: t.Any) -> str:
    """Name ``key`` as a choice (:func:`choice`) that starts at ``value``, and return it: draw its widget with no
    default of its own (no ``value=``, no ``index=``).

    The starting value is set as the key's state where the key holds none yet. :func:`keep` sets every choice through
    the Session State API on every run, and Streamlit warns of a widget given a default as well as a value set that
    way ("created with a default value but also had its value set via the Session State API"): one or the other, so
    a choice's start is its state's.
    """
    choice(prefix, key)
    st.session_state.setdefault(key, value)
    return key


def choices(prefix: str) -> frozenset[str]:
    """Every key named as a choice on the tab of ``prefix`` so far (:func:`choice`)."""
    return frozenset(st.session_state.get(_registry(prefix), ()))


def keep(prefix: str) -> None:
    """Carry every choice of the tab of ``prefix`` across the runs that do not draw it. Call it before its widgets.

    Each run of the tab copies the value of every key named by :func:`choice` into a key no widget owns, and puts
    back any that Streamlit dropped while another tab was open. A value set by a button's callback, or by the tab
    before its widget is drawn, is copied on the next run like any other. The key is then deleted whole and set again
    to that value, in this run (the module docstring): a widget drawn now tells the browser the reader's latest
    value, read first, so nothing they chose is undone, and no older value Streamlit held under the key remains.
    """
    ss = st.session_state
    kept = ss.setdefault(_store(prefix), {})
    for key in ss.setdefault(_registry(prefix), set()):
        if key in ss:
            kept[key] = ss[key]
            # Dropped whole (the value under the key, under its widget's ids, and the key's mapping to them), so
            # no value Streamlit holds under the key from before its widget was first drawn outlives this one.
            del ss[key]
        if key in kept:
            ss[key] = kept[key]


def put(prefix: str, key: str, value: t.Any) -> None:
    """Set a choice before its widget is drawn, on this tab or another (a spec opened into the form)."""
    choice(prefix, key)
    st.session_state[key] = value
    st.session_state.setdefault(_store(prefix), {})[key] = value


def forget(prefix: str, *keys: str) -> None:
    """Drop choices on purpose (a spec opened in their place), so :func:`keep` does not bring them back."""
    kept = st.session_state.get(_store(prefix), {})
    for key in keys:
        st.session_state.pop(key, None)
        kept.pop(key, None)


#: How often a live run's progress is re-read, in seconds.
REFRESH_SECONDS: int = 5

#: Lines of a run's output shown under its progress.
LOG_LINES: int = 30

#: How many of a running job's last lines, every redraw of a bar its own line, its bar is read from
#: (``viz.views.run_progress``): all the last 64 KB ``jobs.tail`` reads, so the main count is still in view while a
#: stage after it redraws its own bar many times.
PROGRESS_LINES: int = 5_000


def invalid(runner: str, argv: t.Sequence[str]) -> str | None:
    """What the runner refuses in ``argv`` before it reads anything, in its own words; ``None`` when it accepts it.

    The runner's own ``get_args``, which parses the command and refuses, as bad arguments (exit 2), every setting it
    knows would fail every participant (``_entry.refuse_unbuildable``, ``_entry.resolve_resample_hz`` and each
    runner's own checks): so any such refusal a runner adds reaches the page with no change here. ``get_args`` reads
    no file, writes nothing and checks no folder (the folder check is the run's first step). What it prints is caught;
    the message of its ``error:`` line is returned (``viz.views.preprocess.command_error``).
    """
    err = io.StringIO()
    try:
        with contextlib.redirect_stderr(err), contextlib.redirect_stdout(io.StringIO()):
            importlib.import_module(f"riseup.run.{runner}").get_args(list(argv))
    except SystemExit as exc:
        if exc.code in (0, None):
            return None
        return pp.command_error(err.getvalue()) or err.getvalue().strip() or "invalid"
    return None


def term(name: str) -> None:
    """Explain a term once, where it first appears on a page (``viz.views.model.GLOSSARY``)."""
    st.caption(model_view.GLOSSARY[name])


def command_box(command: str, *, caption: str | None = None) -> None:
    """The command a button on the page would run, exactly, in a closed box (``machine_view.COMMAND_LABEL``), with
    ``caption`` under it: there to copy, run in a terminal or quote, and in nobody's way otherwise. A command the
    reader has to run themselves (a governed root, a read too large for the page) is drawn open by its caller."""
    with st.expander(machine_view.COMMAND_LABEL):
        st.code(command, language="bash", wrap_lines=True)
        if caption:
            st.caption(caption)


def run_details(command: str | None, lines: t.Sequence[str]) -> None:
    """A running job's command and the latest lines it printed, in one closed box (``machine_view.RUN_DETAILS_LABEL``):
    the page says how the run is going above it, so the reader opens it only to quote the command or read the
    runner's own words."""
    with st.expander(machine_view.RUN_DETAILS_LABEL):
        if command:
            st.code(command, language="bash", wrap_lines=True)
        st.code("\n".join(lines) or machine_view.NOTHING_YET, language="text")


def show_command(runner: str, argv: t.Sequence[str], *, caption: str | None = None) -> str | None:
    """Show the command exactly as it will run, in a closed box (:func:`command_box`); return what the runner would
    refuse before it reads anything (:func:`invalid`), if anything, said open under it."""
    command_box(model_view.command_text(runner, argv), caption=caption)
    problem = invalid(runner, argv)
    if problem:
        st.error(pp.refused_command_words(problem))
    return problem


def check(runner: str, argv: t.Sequence[str], key: str) -> jobs.Finished | None:
    """Run the command's ``--dry-run`` (it writes nothing) and keep what it said for this exact command.

    The result is kept in the session under ``key`` (a key no widget owns) with
    the command it answered, so a later click on the real step can require that
    this exact command was checked.
    """
    with st.spinner("Checking: RISE UP reads what it needs and writes nothing..."):
        done = jobs.run_now(runner, [*argv, "--dry-run"], timeout=CHECK_TIMEOUT)
    st.session_state[key] = {"argv": list(argv), "done": done}
    return done


def checked(argv: t.Sequence[str], key: str) -> jobs.Finished | None:
    """What the dry run of exactly ``argv`` said, if it was run this session; ``None`` otherwise."""
    kept = st.session_state.get(key)
    if kept and kept["argv"] == list(argv):
        return kept["done"]
    return None


def refusal(done: jobs.Finished) -> None:
    """A runner's refusal, in its own words."""
    if done.exit_code is None:
        st.error("The check did not finish in time. Run the command in a terminal to see why.")
        return
    words = (done.errors or "").strip() or (done.output or "").strip()
    st.error("RISE UP refused this, and said why:")
    st.code(words or f"(exit code {done.exit_code}, and nothing printed)", language="text", wrap_lines=True)


def is_live(root: str) -> bool:
    """Whether any run is writing or reading this dataset now (the Preprocess tab's one test)."""
    live, _, _ = tables_pane._is_live(root, state.filesystem())
    return live


#: What a governed dataset shows where a local one has a button that writes.
GOVERNED_WORDS: str = ("This dataset is in cloud storage, so RISE UP writes nothing to it from here: run the "
                       "command above in a terminal, after your own check.")


def governed_or(root: str) -> bool:
    """``True`` where the page may draw a button that writes on ``root``; on a governed root, say why not instead."""
    if guards.is_governed_root(root):
        st.info(GOVERNED_WORDS, icon=":material/terminal:")
        return False
    return True


def run_short(root: str, runner: str, argv: list[str]) -> jobs.RunRecord | None:
    """Launch a step known to take seconds, wait for it, and drop the cached reads it changes.

    Refuses, with a message, a governed root (its command is run from a
    terminal), a command the runner refuses before reading anything
    (:func:`invalid`), or a dataset some other run is writing or reading; the runner's own
    refusal is still the lock.
    """
    if guards.is_governed_root(root):
        st.error("Not started: " + GOVERNED_WORDS)
        return None
    problem = invalid(runner, argv)
    if problem:
        st.error(f"Not started: {problem}")
        return None
    if is_live(root):
        st.warning("Another run is writing or reading this dataset; not started. Try again once it has finished.")
        return None
    record = jobs.launch(runner, argv, root=root, command=model_view.command_text(runner, argv))
    with st.spinner("Writing..."):
        jobs.wait(record, timeout=SHORT_RUN_WAIT)
    cache.forget_root(root)
    return record


def wrote(record: jobs.RunRecord) -> bool:
    """Whether a short step (:func:`run_short`) ended having written what it was asked (its outcome's exit code 0)."""
    outcome = jobs.outcome(record)
    return bool(outcome) and outcome.get("exit_code") == 0


def follow(root: str, record: jobs.RunRecord, *, stop_words: str, key: str) -> None:
    """A long job this app launched, followed while it runs: one bar saying when it started and how far its main
    count has come (``viz.views.run_progress``, drawn by ``style.progress``), **Stop**, and its command and output
    in a closed box (:func:`run_details`), read again every few seconds, as the Preprocess tab follows a build. The one live panel of the Models tab, Results' comparisons and explanations, and the demo.

    For a run whose progress is its own output (a demo dataset being made), where Preprocess reads a build's
    progress from the batches in the store. When the run ends, the dataset's cached reads are dropped and the page
    is drawn again, so it shows the outcome. ``stop_words`` is what the reader is told on **Stop**; ``key`` keys the
    button.
    """
    st.fragment(run_every=REFRESH_SECONDS)(_follow_panel)(root, record, stop_words, key)


def _follow_panel(root: str, record: jobs.RunRecord, stop_words: str, key: str) -> None:
    if jobs.state(record) != jobs.RUNNING:
        cache.forget_root(root)
        st.rerun(scope="app")
    lines = jobs.tail(record, LOG_LINES)
    progress = run_progress.read_progress(jobs.tail(record, PROGRESS_LINES, redraws=True))
    style.progress(progress.fraction, run_progress.running_words(record.started, progress))
    if st.button("Stop", key=key):
        jobs.stop(record)
        st.toast(stop_words)
    run_details(record.command, lines)


#: What to do after a short step (a label file, a split) that ran out of memory, or most likely did: it writes its
#: file whole or not at all, so it is simply run again.
MEMORY_NEXT_STEP: str = "Close other programs and run it again."


def last_outcome(root: str, runner: str, done_words: str) -> None:
    """How the last run of ``runner`` the app started on this dataset ended, in words.

    A run that left no outcome names memory as the likeliest cause
    (``viz.views.machine.NO_OUTCOME_CAUSES``), and one whose outcome records
    ``out_of_memory`` (``_entry.OUT_OF_MEMORY_KEY``) says so plainly
    (``viz.views.machine.OUT_OF_MEMORY``), each with :data:`MEMORY_NEXT_STEP`.
    A command refused before it started (exit 2) is said in the message of its
    ``error:`` line alone (``viz.views.preprocess.command_error``).
    """
    record = jobs.latest_for(root, runner)
    if record is None:
        return
    when = record.started_utc[:16].replace("T", " ")
    outcome = jobs.outcome(record)
    if jobs.state(record) == jobs.RUNNING:
        st.info(f"Still writing (started {when} UTC).", icon="⏳")
        return
    if outcome is None:
        st.warning(f"The last run (started {when} UTC) ended without reporting how. "
                   f"{machine_view.NO_OUTCOME_CAUSES} {MEMORY_NEXT_STEP}", icon="⚠️")
        return
    code = outcome.get("exit_code")
    if outcome.get(_entry.OUT_OF_MEMORY_KEY):
        st.error(f"Last run ({when} UTC) stopped without writing: {machine_view.OUT_OF_MEMORY} {MEMORY_NEXT_STEP}",
                 icon="❌")
        with st.expander("What the run printed"):
            st.code("\n".join(jobs.tail(record, LOG_LINES)), language="text", wrap_lines=True)
    elif code == 0:
        st.success(f"Last run ({when} UTC): {done_words}", icon="✅")
    elif code == _entry.EXIT_ALREADY_COMPLETE:
        st.info(f"Last run ({when} UTC): nothing written, since a file of that name exists. Tick *Replace* to "
                "replace it.", icon="ℹ️")
    elif code == pp.EXIT_BAD_OPTIONS and (problem := pp.command_error(jobs.tail(record, LOG_LINES))):
        st.error(f"Last run ({when} UTC) did not start: RISE UP refused the command: {problem}", icon="❌")
    else:
        st.error(f"Last run ({when} UTC) stopped without writing, and said why:", icon="❌")
        st.code("\n".join(jobs.tail(record, LOG_LINES)), language="text", wrap_lines=True)
