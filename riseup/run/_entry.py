"""What every runner's ``main`` shares: a clean stop, one exit code for "busy", and a root that is named.

**A root flag is never empty.** ``--data-root ""`` (a shell variable that
was empty) would otherwise be read as the current directory, a root nobody
named. Every runner's root flags (``--data-root``, and ``--cache-root``,
``--kept-root``, ``--root`` where a runner takes one) parse through
:func:`dataset_root` (or :func:`dataset_root_path`, for a runner that holds
its root as a ``Path``), which refuses an empty or blank value as bad
arguments (exit 2). An omitted flag keeps each runner's own meaning.

**A stop must reach ``finally``.** The dashboard stops a run with SIGTERM, whose
default action ends the process on the spot -- no ``finally``, so no marker
removed and no half-written temp file cleaned up. Converting it into
``SystemExit`` lets the interpreter unwind as it does for Ctrl-C. The store is
resumable either way (a batch is written whole or not at all); this only keeps
the marker from outliving the run. Windows has no SIGTERM to send, so there the
dashboard's Stop is a file the run watches, which runs the same handler
(``io/processes.listen_for_stop``).

**Exit codes**, shared by every runner: 0 done, 1 refused, 2 bad arguments,
:data:`EXIT_ALREADY_COMPLETE` the store or run is already complete,
:data:`EXIT_RUN_IN_PROGRESS` another run is writing this store,
:data:`EXIT_OUT_OF_MEMORY` the computer ran out of memory, 143 stopped by
SIGTERM (128 + 15, the shell's own convention). A runner returns the constant,
never its value, and a refusal over a stale build or index is 1, refused: it is
not complete, and a launcher reads 3 as "nothing to do". A runner may add
codes of its own (``riseup.run.experiment``'s ``EXIT_PAUSED``).

**Out of memory is said plainly.** A ``MemoryError`` that reaches
:func:`run_main` (an allocation the computer could not make; on Windows the
commonest way a run meets the end of its memory, where Linux's kernel ends the
process instead) prints one plain sentence -- the computer ran out of memory,
and what to do: close other programs, and, where the runner takes them, fewer
participants at a time or fewer worker processes (:func:`out_of_memory_words`)
-- rather than a traceback, records ``"out_of_memory": true`` in the outcome,
and exits :data:`EXIT_OUT_OF_MEMORY`. A runner that knows more says more and
exits the same way (``riseup.run.experiment``: a search paused by it). An
estimate refused above a memory ceiling the run was given
(``io.processes.MemoryCeiling``: an array model's arrays over
``--memory-limit-gib``) is a ``MemoryError`` too, and is said as what it is, a
refusal (exit 1), never as the computer running out.

**A retired flag is refused, saying why.** A flag no runner takes any more
(:data:`RETIRED_FLAGS`) is still parsed, hidden from ``--help``
(:func:`add_retired_flags`), so a command that names it fails with the reason
(:func:`retired_flag_refusal`, exit 2) rather than argparse's bare
"unrecognized arguments", or a meaning it no longer has.

**A warning is one plain line.** Python prints a warning as two lines that
name the file, the line number and the line of code that raised it, which a
reader of the run's output (a terminal, the dashboard's log) has no use for.
:func:`run_main` prints each one as ``Warning: <message>`` instead
(:func:`plain_warning`), for the runner's process and only while it runs:
which warnings are shown, and how often, is unchanged, and so is the code
that raises them.

**The outcome, for whoever launched the run.** When :data:`RESULT_ENV` names a
file, :func:`run_main` writes the run's outcome there as JSON on the way out --
the exit code, the process's peak memory (``peak_rss_bytes``,
``io.processes.peak_rss_bytes``: this process's, a pool's workers not counted;
``null`` where the platform cannot say), and whatever the runner added with
:func:`report` (a batched runner adds who was written, refused and failed) -- renamed into place whole, since
a launcher takes the file's existence for the run's end. The dashboard sets it to a
file in its own run folder, so a finished run can say "4 refused" from a record
rather than from its log. An environment variable rather than a flag, so the
command a user is shown is exactly the command they would type; and never a
file in the dataset, which may be a bucket.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import importlib.util
import json
import os
import shlex
import signal
import sys
import typing as t
import warnings
from pathlib import Path

from riseup.preprocessing.build_settings import BuildSettings, BuildSettingsMismatch
from riseup.preprocessing.io import paths, processes, run_marker
from riseup.preprocessing.io.run_marker import RunInProgress

#: The store, or the run, is already complete and no overwrite was asked for.
EXIT_ALREADY_COMPLETE: int = 3

#: Another run holds this store's marker.
EXIT_RUN_IN_PROGRESS: int = 4

#: Stopped by SIGTERM: ``run_marker.EXIT_STOPPED``, which the training engine raises too.
EXIT_STOPPED: int = run_marker.EXIT_STOPPED

#: The computer ran out of memory (a ``MemoryError``): said plainly, and recorded as ``"out_of_memory": true``.
EXIT_OUT_OF_MEMORY: int = 6

#: The outcome record's key saying the run ran out of memory; a launcher reads it (the dashboard's job page).
OUT_OF_MEMORY_KEY: str = "out_of_memory"

#: The options that ask a runner for less at once, by ``dest``, each with its words: the flag a user passes.
_SMALLER_STEPS: dict[str, str] = {
    "subjects": "fewer participants at a time (--subjects)",
    "participants": "fewer participants at a time (--participants)",
    "workers": "fewer worker processes (--workers)",
}


#: The environment variable naming the file a run's outcome is written to.
RESULT_ENV: str = "RISEUP_RESULT_JSON"

#: What the runner has added to its outcome with :func:`report`.
_outcome: dict[str, t.Any] = {}

#: The command this process is running, for the marker a run holds. Set by
#: :func:`run_main`; a runner called directly (a test) falls back to its name.
_command: str | None = None


def command_line(name: str) -> str:
    """The command being run, as a user would type it."""
    return _command or f"python -m riseup.run.{name}"


def dataset_root(text: str) -> str:
    """The ``type=`` of a runner's root flag: the value as given, refused when empty or blank.

    An empty value is never read as the current directory: it is almost always
    a shell variable that was not set, and reading wherever the command ran
    from is a read of a root nobody named.

    Parameters
    ----------
    text : str
        The flag's value: a local path or a ``gs://`` URI.

    Returns
    -------
    str
        ``text``, unchanged.

    Raises
    ------
    argparse.ArgumentTypeError
        ``text`` is empty or only whitespace; argparse reports it as bad
        arguments (exit 2), naming the flag.
    """
    if not text.strip():
        raise argparse.ArgumentTypeError(
            f"is empty ({text!r}): name the dataset root, a local path or a gs:// URI (an empty value, often an "
            "unset shell variable, is never read as the current directory)")
    return text


def dataset_root_path(text: str) -> Path:
    """:func:`dataset_root` for a runner that holds its root as a ``Path``."""
    return Path(dataset_root(text))



#: A build runner's options that are no setting of the build, and so are not in
#: its record: where the data is, what to do this time (overwrite, a dry run, a
#: limit), the budget a read is held to, and the feature sweep's own settings,
#: which its feature store records.
NOT_BUILD_SETTINGS: frozenset[str] = frozenset({
    "help", "data_root", "cache_root", "overwrite", "dry_run", "limit", "status", "local",
    "workbench", "reconcile_only", "force_full_read", "byte_budget_gib", "allow_stale_index",
    "backfill_sessions", "canonical_resource_id", "cache_resource_id", "with_features",
    "window_length", "window_step_size", "max_gap_days", "min_valid_days_per_window",
    "min_populated_profile_bins", "cosinor_transform", "signal_column",
})

#: Build settings recorded but left out of the fingerprint: who was processed and
#: how many at a time decide who is in the store and how fast it was written,
#: never what a row holds. So a resume may change them (``workers`` above all: a
#: build started on every core may be finished gently).
UNHASHED_SETTINGS: frozenset[str] = frozenset({"participants", "subjects", "batch_size", "workers", "no_qc"})


def positive_int(unit: str) -> t.Callable[[str], int]:
    """An argparse type: a whole number above 0, of ``unit``."""

    def parse(text: str) -> int:
        try:
            value = int(text)
        except ValueError as error:
            raise argparse.ArgumentTypeError(f"not a whole number of {unit}: {text!r}") from error
        if value < 1:
            raise argparse.ArgumentTypeError(f"a positive whole number of {unit}, got {text!r}")
        return value

    return parse


class ExamplesHelpFormatter(argparse.ArgumentDefaultsHelpFormatter):
    """``--help`` for a runner whose description is one line and whose ``epilog`` holds usage examples.

    Each option's default is shown, and a line of text is wrapped to the terminal, as argparse does; but every line
    break is kept, and an indented line (an example command, a comment above it) is printed exactly as it is typed,
    so a command can be copied from the help.
    """

    def _fill_text(self, text: str, width: int, indent: str) -> str:
        fill = super()._fill_text
        return "\n".join(indent + line if not line or line[:1].isspace() else fill(line, width, indent)
                         for line in text.splitlines())


#: How ``--help`` names the W&B account a run is tracked under: the user's own, which no runner takes.
WANDB_LOGIN: str = "under your own W&B login (wandb login, or the WANDB_API_KEY variable)"


def _build_workers(text: str) -> int:
    """``--workers`` of a store build: a positive whole number, and on Windows no more than a process pool takes."""
    value = positive_int("workers")(text)
    if os.name == "nt" and value > processes.WINDOWS_MAX_POOL_WORKERS:
        raise argparse.ArgumentTypeError(
            f"at most {processes.WINDOWS_MAX_POOL_WORKERS} on Windows, whose process pools take no more; got {value}")
    return value


def add_workers_argument(parser: argparse.ArgumentParser) -> None:
    """``--workers N`` of the raw-sensor store builds (``io/batch_run.run_batches``' ``workers``), defined once."""
    parser.add_argument(
        "--workers", type=_build_workers, default=1, metavar="N",
        help="Participants computed at once, each in its own process (default: 1, one at a time). It changes only "
             "the speed: the tables are the same bytes whatever N, and a resume may use another N. Each process "
             "holds one participant's recording, so the memory used grows with N; if the computer runs out, run "
             "again with a smaller N and the build resumes.",
    )


def build_settings(runner: str, args: argparse.Namespace, **extra: t.Any) -> BuildSettings:
    """What this build is made with, for its record (``build_settings.BuildSettings``).

    Every option of ``args`` but :data:`NOT_BUILD_SETTINGS` and retired flags,
    as the runner resolved it, plus ``extra``: a setting the build depends on
    that is not one of its flags (EmbracePlus's index parameters).
    """
    settings = {k: v for k, v in sorted(vars(args).items())
                if k not in NOT_BUILD_SETTINGS and not k.startswith("retired_")}
    settings.update(extra)
    return BuildSettings(runner=runner, settings=settings,
                         unhashed=tuple(sorted(UNHASHED_SETTINGS & set(settings))))


#: The library the EDA and BVP pipelines wrap (``sensors.eda``, ``sensors.bvp``), installed by the ``e4`` extra and
#: imported only inside them, so a build asking for either is refused up front where it is missing
#: (:func:`refuse_unbuildable`).
NEUROKIT_MODULE: str = "neurokit2"


def refuse_unbuildable(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """Refuse, before any signal is read, raw-sensor build settings that would fail every participant.

    Each of these fails only after a participant's whole pipeline has run, so on
    a cohort it would cost the whole build for nothing. The rules are the
    preprocessing package's own; this calls them once, up front, and reports
    a breach as bad arguments (exit 2):

    - ``--sensors`` without ``accelerometer``, which owns the epoch grid, wear
      and sleep (``sensors_extraction.extract_epochs``);
    - ``--sensors`` with ``eda`` or ``bvp`` where NeuroKit2, which processes
      both (the ``e4`` extra, :data:`NEUROKIT_MODULE`), is not installed;
      a reconciliation (``--reconcile-only``) reads no signal, so it is not
      refused for it;
    - ``--aggregate-to`` that does not coarsen ``--epoch-length-s``
      (``tables.epochs.validate_aggregation_lengths``);
    - a sleep-search window the pipeline cannot stage
      (``sensors.accelerometer.sleep_window.check_day_window``).
    """
    from riseup.preprocessing import rawsignal
    from riseup.preprocessing.sensors.accelerometer import sleep_window
    from riseup.preprocessing.tables import epochs

    sensors = getattr(args, "sensors", None)
    if sensors is not None and rawsignal.MODALITY_ACCELEROMETER not in sensors:
        parser.error(f"--sensors must include {rawsignal.MODALITY_ACCELEROMETER!r}: it sets the epoch grid, wear "
                     "and sleep, so a build without it fails for every participant")
    needs_neurokit = [s for s in (rawsignal.MODALITY_EDA, rawsignal.MODALITY_BVP) if s in (sensors or ())]
    if (needs_neurokit and not getattr(args, "reconcile_only", False)
            and importlib.util.find_spec(NEUROKIT_MODULE) is None):
        need = "needs" if len(needs_neurokit) == 1 else "need"
        parser.error(f"--sensors includes {' and '.join(needs_neurokit)}, which {need} NeuroKit2, and it is not "
                     "installed, so every participant would fail: install the e4 extra (riseup[e4]), or pass "
                     f"--sensors {rawsignal.MODALITY_ACCELEROMETER}")
    if args.aggregate_to != epochs.NO_AGGREGATE:
        try:
            epochs.validate_aggregation_lengths(args.epoch_length_s, int(args.aggregate_to))
        except ValueError as error:
            parser.error(f"--aggregate-to {args.aggregate_to} with --epoch-length-s {args.epoch_length_s}: {error}")
    try:
        sleep_window.check_day_window((args.day_window_base, args.day_window_period))
    except ValueError as error:
        parser.error(f"--day-window-base/--day-window-period: {error}")


#: Flags no runner takes any more, each with the reason a command naming one is refused.
RETIRED_FLAGS: dict[str, str] = {
    # The small-cohort refusals of riseup.run.windowing and riseup.run.pretrain went with the
    # disclosure floors, so there is nothing left to waive.
    "--allow-small-cohort": (
        "--allow-small-cohort is retired: RISE UP computes on a cohort of any size, so there is no "
        "refusal to waive. Drop the flag. Keeping to a dataset's disclosure rule is the researcher's "
        "job when they export a result."),
}


def _retired_dest(flag: str) -> str:
    return "retired_" + flag.lstrip("-").replace("-", "_")


def add_retired_flags(parser: argparse.ArgumentParser, *flags: str) -> None:
    """Parse each of ``flags`` (keys of :data:`RETIRED_FLAGS`), hidden from ``--help``, for :func:`retired_flag_refusal`."""
    for flag in flags:
        if flag not in RETIRED_FLAGS:
            raise ValueError(f"{flag} is not a retired flag; known: {sorted(RETIRED_FLAGS)}")
        parser.add_argument(flag, dest=_retired_dest(flag), action="store_true", help=argparse.SUPPRESS)


def retired_flag_refusal(args: argparse.Namespace) -> str | None:
    """Why the command is refused, when it names a retired flag; ``None`` when it names none.

    A runner prints it and returns 2 (bad arguments) before anything is read.
    """
    for flag, reason in RETIRED_FLAGS.items():
        if getattr(args, _retired_dest(flag), False):
            return f"error: {reason}"
    return None


def _stop(signum, frame) -> None:  # pragma: no cover - exercised in a subprocess test
    raise SystemExit(EXIT_STOPPED)


def report(**fields: t.Any) -> None:
    """Add ``fields`` to this run's outcome record (see :data:`RESULT_ENV`)."""
    _outcome.update(fields)


def report_batches(result: t.Any) -> None:
    """Record an ``io/batch_run.BatchRunResult``: written, refused, failed, batches."""
    report(
        n_written=int(result.n_written),
        refused=[{"participant_id": p, "reason": r} for p, r in result.refused],
        failed=[{"participant_id": p, "message": m} for p, m in result.failed],
        n_batches=int(result.n_batches),
        n_batches_pending=int(result.n_batches_pending),
        complete=bool(result.complete),
    )


def out_of_memory_words(args: t.Any = None, detail: str = "") -> str:
    """What a run that ran out of memory prints: what happened, and what to do, in plain words.

    The next steps name only the options ``args`` (the runner's parsed
    arguments) has: ``--subjects`` or ``--participants``, and ``--workers``.

    Parameters
    ----------
    args : argparse.Namespace, optional
        The runner's arguments; ``None`` (not parsed yet) names no option.
    detail : str
        What the error said (an allocation's size), shown in brackets when given.
    """
    steps = [words for dest, words in _SMALLER_STEPS.items() if args is not None and hasattr(args, dest)]
    smaller = f"; or ask for less at once: {', '.join(steps)}" if steps else ""
    said = f" ({detail})" if detail else ""
    return (f"this computer ran out of memory, and the run stopped{said}. Close other programs and run the same "
            f"command again{smaller}; or run it on a computer with more memory.")


#: What every raw-sensor runner's participant-subset options say in ``--help`` (:func:`already_complete_words`).
SUBSET_STORE_HELP: str = ("A store built for some participants only counts as complete: a later run without "
                          "--overwrite adds no one (exit 3), and --overwrite rebuilds it for those it names.")


def already_complete_words(root: t.Any, participants: t.Sequence[str], *, recorded: str,
                           unrecorded: t.Sequence[str] = ()) -> str:
    """What a raw-sensor build's exit-3 message says after "already holds an epoch table": how to add participants.

    A store built for some participants only (``--subjects``; ``--participants``)
    is complete, so a later run without ``--overwrite`` exits
    :data:`EXIT_ALREADY_COMPLETE` and adds no one: adding participants to an
    existing store is not supported, and ``--overwrite`` rebuilds it. The build
    record (``wearables/_BUILD.json``) records the participants named
    (:data:`UNHASHED_SETTINGS`), so where it holds them this says how many of
    the participants this command would process the store lacks; where it
    cannot say (no record, or a subset option it does not record, ``--limit``),
    a general sentence.

    Parameters
    ----------
    root : Path or str
        The dataset root.
    participants : sequence of str
        The participants this command would process.
    recorded : str
        The runner's option ``dest`` naming participants, recorded in the build settings (``"subjects"``,
        ``"participants"``).
    unrecorded : sequence of str
        The runner's other options that pick a subset and are not recorded (``"--limit"``).
    """
    from riseup.preprocessing.io import canonical

    flag = "--" + recorded.replace("_", "-")
    build = canonical.read_build_record(root) or {}
    named = (build.get("settings") or {}).get(recorded)
    if named:
        built, now = {str(p) for p in named}, {str(p) for p in participants}
        missing = now - built
        if not missing:
            return "Pass --overwrite to rebuild it."
        if built <= now:
            return (f"This store was built for {len(built):,} of the {len(now):,} participants ({flag}): a store built "
                    "for some participants counts as complete, so to add the others, rebuild it with --overwrite.")
        return (f"This store was built for {len(built):,} participant(s) ({flag}), and {len(missing):,} of the "
                f"{len(now):,} this command would process are not in it: a store built for some participants counts "
                "as complete, so to add them, rebuild it with --overwrite.")
    options = " or ".join([flag, *unrecorded])
    return ("Pass --overwrite to rebuild it. A store built for some participants only (" + options + ") counts as "
            "complete too: to add the others, rebuild it with --overwrite.")


def _write_outcome(name: str, exit_code: int) -> None:
    target = os.environ.get(RESULT_ENV)
    if not target:
        return
    record = {
        "runner": name,
        "command": _command,
        "exit_code": int(exit_code),
        "finished_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "peak_rss_bytes": processes.peak_rss_bytes(),
        **_outcome,
    }
    # Renamed into place whole: a launcher reads the run as finished once the file exists
    # (``jobs.state``), so a file written in place could be read half-written.
    try:
        paths.write_bytes(Path(target), json.dumps(record, indent=2, default=str).encode("utf-8"), None)
    except OSError as exc:  # the record is a courtesy; it must not fail the run
        print(f"could not write the run outcome to {target}: {exc}", file=sys.stderr)


def _utf8_output() -> None:
    """Make stdout and stderr write UTF-8, whatever they are attached to.

    A stream's encoding is the locale's unless it is a console, and on Windows the
    locale's is a code page (cp1252) lacking characters the runners print (``├──``,
    ``−``): a run whose output goes to a file or a pipe (the dashboard's job log, a
    user's ``> log.txt``) would stop on its first such line with a
    ``UnicodeEncodeError``. A stream already in UTF-8 is left alone.
    """
    for stream in (sys.stdout, sys.stderr):
        encoding = (getattr(stream, "encoding", None) or "").lower().replace("-", "").replace("_", "")
        if encoding != "utf8" and hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")


#: What starts a warning's line in a run's output (:func:`plain_warning`).
WARNING_LEAD: str = "Warning: "


def plain_warning(message: Warning | str, category: type[Warning], filename: str, lineno: int,
                  line: str | None = None) -> str:
    """A warning as a runner prints it: one line, :data:`WARNING_LEAD` and its message.

    The ``warnings.formatwarning`` :func:`run_main` sets: the file, line number,
    category and line of code Python would add are left out, since the reader
    of a run's output acts on the message alone.
    """
    return f"{WARNING_LEAD}{message}\n"


def run_main(
    name: str,
    run: t.Callable[[t.Any], int],
    get_args: t.Callable[[list[str] | None], t.Any],
    argv: list[str] | None,
) -> int:
    """Parse, run, turn the shared outcomes (a live marker, a settings mismatch, out of memory) into exit codes, and
    record the outcome. Every warning raised meanwhile is printed as one plain line (:func:`plain_warning`). On macOS
    the worker processes the run starts return the memory they free (``io.processes.return_freed_memory``, set in
    this process's environment, which they inherit, unless the user set it; the runner's own process keeps what it
    started with, since the allocator reads the setting only at a process's start)."""
    global _command
    _utf8_output()
    words = sys.argv[1:] if argv is None else list(argv)
    _command = f"python -m riseup.run.{name} {shlex.join(words)}".rstrip()
    _outcome.clear()
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, _stop)
    if processes.STOP_BY_FILE:  # Windows: nothing can send SIGTERM, so a stop request is a file
        processes.listen_for_stop(os.environ.get(processes.STOP_FILE_ENV))
    # Set for this run and put back after it, so a runner called in-process (a test, a script) leaves the caller's.
    formatwarning = warnings.formatwarning
    warnings.formatwarning = plain_warning
    freed_for_workers = processes.return_freed_memory(os.environ)
    code = 1
    args = None
    try:
        args = get_args(argv)
        code = run(args)
    except RunInProgress as exc:
        print(f"\nREFUSING TO START: {exc}", file=sys.stderr)
        code = EXIT_RUN_IN_PROGRESS
    except BuildSettingsMismatch as exc:
        print(f"\nREFUSED: {exc}", file=sys.stderr)
        code = 1
    except processes.MemoryCeiling as exc:  # an estimate over a ceiling the run was given: a refusal, not a shortage
        print(f"\nREFUSED: {exc}", file=sys.stderr)
        code = 1
    except MemoryError as exc:  # an allocation the computer could not make: said plainly, never a traceback
        print(f"\nOUT OF MEMORY: {out_of_memory_words(args, str(exc))}", file=sys.stderr)
        report(**{OUT_OF_MEMORY_KEY: True})
        code = EXIT_OUT_OF_MEMORY
    except SystemExit as exc:  # a stop, or argparse refusing the arguments
        code = exc.code if isinstance(exc.code, int) else 1
        raise
    finally:
        warnings.formatwarning = formatwarning
        if freed_for_workers:
            os.environ.pop(processes.MALLOC_LARGE_CACHE_ENV, None)
        _write_outcome(name, code)
    return code
