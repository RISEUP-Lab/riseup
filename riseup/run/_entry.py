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

**A stop is one plain line.** Ctrl-C (a ``KeyboardInterrupt``) and a stop
request (SIGTERM, or the stop file) unwind through every ``finally`` first, so
the marker is gone and a batch is written whole or not at all; then
:func:`run_main` prints one line saying the run stopped and what to do
(:func:`stopped_words`), never a traceback, and exits
:data:`EXIT_INTERRUPTED` (Ctrl-C) or :data:`EXIT_STOPPED`. The line says to run
the same command again only for a runner whose stopped run continues where it
stopped (:data:`RESUMING_RUNNERS`); a runner whose stopped run leaves something
the same command refuses says what to do in its own words (``riseup.run.demo``).
Called from Python (:func:`call`), Ctrl-C prints the same line and stays a
``KeyboardInterrupt``: an interrupt stops the caller's own code too (a loop over
folders that catches :class:`CommandError` would otherwise carry on), as an
interrupt in a notebook is expected to.

**Exit codes**, shared by every runner: 0 done, 1 refused, 2 bad arguments,
:data:`EXIT_ALREADY_COMPLETE` the store or run is already complete,
:data:`EXIT_RUN_IN_PROGRESS` another run is writing this store,
:data:`EXIT_OUT_OF_MEMORY` the computer ran out of memory,
:data:`EXIT_INTERRUPTED` interrupted by Ctrl-C (130, 128 + 2) and
:data:`EXIT_STOPPED` stopped by SIGTERM (143, 128 + 15: the shell's own
convention for both). A runner returns the constant,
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
and exits :data:`EXIT_OUT_OF_MEMORY`. It says to run the same command again,
and that the run continues where it stopped, only for a
:data:`RESUMING_RUNNERS` runner, and then names no option the resume would
refuse (:data:`PLAN_OPTIONS`: fewer participants at a time is not among its
steps). The raw-sensor builds end so when one
participant's processing runs out too (``io.batch_run``), leaving that batch
unwritten. A runner that knows more says more and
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
import ast
import collections.abc
import contextlib
import datetime as _dt
import importlib
import importlib.util
import json
import multiprocessing
import os
import shlex
import signal
import sys
import typing as t
import warnings
from pathlib import Path

from riseup import docs_site
from riseup.preprocessing.build_settings import BuildSettings, BuildSettingsMismatch, recorded_setting
from riseup.preprocessing.io import paths, processes, run_marker
from riseup.preprocessing.io.run_marker import RunInProgress
from riseup.preprocessing.tables import daily as daily_table

#: The command as typed is refused before anything runs: argparse's code for an option it refuses, shared by a
#: runner's own refusal of an option and of a dataset folder that does not exist (:func:`refuse_missing_folder`).
EXIT_BAD_OPTIONS: int = 2

#: The store, or the run, is already complete and no overwrite was asked for.
EXIT_ALREADY_COMPLETE: int = 3

#: Another run holds this store's marker; or, for a run that would write it, a model run is reading it
#: (``run_marker.TablesBeingRead``).
EXIT_RUN_IN_PROGRESS: int = 4

#: Stopped by SIGTERM: ``run_marker.EXIT_STOPPED``, which the training engine raises too.
EXIT_STOPPED: int = run_marker.EXIT_STOPPED

#: Interrupted by Ctrl-C (a ``KeyboardInterrupt``): 128 + 2, SIGINT's number, the shell's convention as
#: :data:`EXIT_STOPPED` is SIGTERM's.
EXIT_INTERRUPTED: int = 130

#: The computer ran out of memory (a ``MemoryError``): said plainly, and recorded as ``"out_of_memory": true``.
EXIT_OUT_OF_MEMORY: int = 6

#: The runners whose run, stopped part-way (Ctrl-C, a stop request, the computer running out of memory), continues
#: where it stopped when the same command is run again without ``--overwrite``: what they wrote is kept whole (a
#: batch, a shard, a part, a round or a checkpoint), and the rest is done. Their stop line and out-of-memory sentence
#: say so (:func:`stopped_words`, :func:`out_of_memory_words`); every other runner's say only that the run stopped.
RESUMING_RUNNERS: frozenset[str] = frozenset({
    "aou", "aou_materialize", "axivity", "coverage", "e4", "embed", "eplus", "eplus_materialize", "experiment",
    "explain", "pretrain", "windowing",
})

#: The outcome record's key saying the run ran out of memory; a launcher reads it (the dashboard's job page).
OUT_OF_MEMORY_KEY: str = "out_of_memory"

#: The options that ask a runner for less at once, by ``dest``, each with its words: the flag a user passes.
_SMALLER_STEPS: dict[str, str] = {
    "participants": "fewer participants at a time (--participants)",
    "workers": "fewer worker processes (--workers)",
}

#: The options a resumed raw-sensor build must keep as it started, by ``dest``, beside its fingerprinted settings:
#: they choose who is processed and in which batches, and a resume that changes them is refused
#: (``io.batch_run``'s plan check). So the advice to a run of :data:`RESUMING_RUNNERS` never names one.
PLAN_OPTIONS: frozenset[str] = frozenset({"participants", "limit", "batch_size"})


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
            f"is empty ({text!r}): name the dataset folder, a local path or a gs:// URI (an empty value, often an "
            "unset shell variable, is never read as the current directory)")
    return text


def dataset_root_path(text: str) -> Path:
    """:func:`dataset_root` for a runner that holds its root as a ``Path``."""
    return Path(dataset_root(text))


def refuse_missing_folder(root: t.Any, filesystem: t.Any = None) -> int | None:
    """Refuse a local dataset folder that does not exist: :data:`EXIT_BAD_OPTIONS`, or ``None`` when it exists.

    Every command that reads a dataset folder answers a missing one the same way, before it reads, writes or creates
    anything in it: ``error: no such dataset folder: <path>`` on stderr and exit code 2, the path as ``pathlib.Path``
    writes it, whichever form the caller holds. Where the call sits among a runner's other exit-2 refusals of its
    options differs by runner; ``riseup.run.aou`` prints its mode first, since with no ``--data-root`` the folder may
    be its local default. The folder was named on the command line, so a wrong one is a usage error, as argparse
    answers a bad option, and the line names it before a folder check, a spec or a record could explain its absence
    in their own terms (a missing ``dataset_description.json``, a run not found). A path that is not a folder (a file)
    is answered the same way. A bucket (``filesystem`` given, or a URI such as ``gs://``, ``paths.is_remote``) goes
    on to the listing that answers it. ``riseup.run.demo`` does not call it: making the folder is its job.

    Parameters
    ----------
    root : str or Path
        The dataset folder as the command holds it: ``--data-root`` as typed, or as ``paths.resolve`` returned it.
    filesystem : pyarrow.fs.FileSystem, optional
        The filesystem that addresses a bucket, as ``paths.resolve`` returns it; ``None`` for a local folder.

    Returns
    -------
    int or None
        :data:`EXIT_BAD_OPTIONS` once the line is printed; ``None`` when the folder exists or is a bucket.
    """
    if filesystem is not None or paths.is_remote(root):
        return None
    folder = Path(root)
    if folder.is_dir():
        return None
    print(f"error: no such dataset folder: {folder}", file=sys.stderr)
    return EXIT_BAD_OPTIONS


#: How a refusal written for Python names an argument, and the option of a command that sets it
#: (:func:`refusal_words`).
_OPTIONS_FOR_ARGUMENTS: tuple[tuple[str, str], ...] = (
    ("overwrite=True", "--overwrite"),
    ("force_full_read=True", "--force-full-read"),
    ("raise byte_budget ", "raise --byte-budget-gib "),
)


def refusal_words(error: BaseException | str, *, lead: str = "") -> str:
    """A library's refusal as a command prints it: with one prefix, and the command's options in place of Python's.

    The library speaks to its Python callers ("pass overwrite=True"); a command's reader has ``--overwrite``. A byte
    budget's refusal (``io.budget.refusal``) begins with its own ``error:``, so it is printed as it is.

    Parameters
    ----------
    error : BaseException or str
        The refusal.
    lead : str, optional
        What the refusal is about, put after the prefix (``"the participants file cannot be read: "``).
    """
    text = str(error)
    for argument, option in _OPTIONS_FOR_ARGUMENTS:
        text = text.replace(argument, option)
    return text if text.startswith("error:") else f"REFUSED: {lead}{text}"


def description_refusal(root: t.Any, filesystem: t.Any = None) -> str | None:
    """Why a dataset folder's tables cannot be located, as the folder check says it; ``None`` when they can.

    The tables' format is the one ``dataset_description.json`` declares (``TabularFileFormat``). A command that
    reads the tables (``check_tables``, ``coverage``) says what is missing or wrong in the words of the device
    commands' folder check (``compliance.check_dataset_description``), which name the field and what to write, not
    in the store's own (``canonical.dataset_tabular_format``), which name its Python argument. A bucket
    (``paths.is_remote``), which that check does not read, keeps the store's words.
    """
    from riseup.preprocessing.datasets import compliance
    from riseup.preprocessing.io import canonical

    try:
        canonical.resolve_format(root, None, filesystem)
    except ValueError as error:
        if filesystem is not None or paths.is_remote(root):
            return str(error)
        failed = [check for check in compliance.check_dataset_description(root, source_needed=False)
                  if check.status == compliance.FAIL]
        return " ".join(f"{check.name}: {check.detail}" for check in failed) or str(error)
    return None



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
#: build started on every core may be finished gently). ``subjects`` is what the
#: Axivity command's ``participants`` was called (``build_settings.RENAMED_SETTINGS``).
UNHASHED_SETTINGS: frozenset[str] = frozenset({"participants", "subjects", "batch_size", "workers", "no_qc"})


def positive_int(unit: str) -> t.Callable[[str], int]:
    """An argparse type: a whole number above 0, of ``unit``."""

    def parse(text: str) -> int:
        try:
            value = int(text)
        except ValueError as error:
            raise argparse.ArgumentTypeError(f"must be a whole number of {unit}, 1 or more, not {text}") from error
        if value < 1:
            raise argparse.ArgumentTypeError(f"must be a whole number of {unit}, 1 or more, not {text}")
        return value

    return parse


def min_valid_hours_per_day(text: str) -> int:
    """The ``type=`` of ``--min-valid-hours-per-day``: a whole number of hours from 1 to 24.

    Shared by every runner that takes the option (``axivity``, ``e4``, ``eplus``
    and ``windowing``), so each refuses a bad value as it parses, as bad
    arguments (exit 2), with argparse's message naming the option. The rule is
    the day table's own (``tables.daily.check_min_valid_hours_per_day``), called
    here on the number typed rather than restated: at 0 or below a day with no
    wear would count as a valid day, above 24 no day could be valid, and the
    ``daily`` table records the value as a whole number. ``16.0`` is read as 16.

    Parameters
    ----------
    text : str
        The option's value, as typed.

    Returns
    -------
    int
        The hours.

    Raises
    ------
    argparse.ArgumentTypeError
        ``text`` is not a number, or the day table's rule refuses it.
    """
    try:
        value = float(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError(
            f"must be a whole number of hours from 1 to {daily_table.HOURS_PER_DAY}, not {text}") from error
    hours = int(value) if value.is_integer() else value
    try:
        daily_table.check_min_valid_hours_per_day(hours)
    except (TypeError, ValueError) as error:
        # argparse names the option before the message; the day table's rule names its parameter (K1's form).
        raise argparse.ArgumentTypeError(
            option_refusal(None, error, name="min_valid_hours_per_day", value=hours)) from error
    return int(hours)


#: Each ``type=`` of a runner's option that reads a number by a rule of its own, with the kind of number it gives,
#: so that a launcher drawing the option (the dashboard's settings, ``viz.views.preprocess``) draws a number, as it
#: does for ``type=int`` or ``type=float``.
NUMBER_TYPES: dict[t.Callable[[str], t.Any], type] = {min_valid_hours_per_day: int}


class _DefaultShown(argparse.HelpFormatter):
    """Each option's default after its help, ``(default: 60)``, as the command line would take it: a list as its
    items joined by spaces. Nothing for a default of ``None`` (worked out at run time, which the help says in words),
    ``False`` or nothing at all (an empty text or list), for a flag (it is off unless given), for a required option,
    or where the help names the default itself."""

    def _get_help_string(self, action: argparse.Action) -> str:
        text = action.help or ""
        default = action.default
        if (default is None or default is False or default is argparse.SUPPRESS or action.required
                or action.nargs == 0 or "%(default)" in text
                or isinstance(default, (str, list, tuple)) and not default
                or not action.option_strings and action.nargs not in (argparse.OPTIONAL, argparse.ZERO_OR_MORE)):
            return text
        shown = " ".join(str(v) for v in default) if isinstance(default, (list, tuple)) else str(default)
        return f"{text} (default: {shown.replace('%', '%%')})"


class CommandHelpFormatter(_DefaultShown, argparse.RawDescriptionHelpFormatter):
    """``--help`` for a runner whose description is its module's docstring: printed as it is written, as
    ``argparse.RawDescriptionHelpFormatter`` prints it, with each option's default after its help
    (:class:`_DefaultShown`)."""


class ExamplesHelpFormatter(_DefaultShown):
    """``--help`` for a runner whose ``epilog`` holds its usage examples, printed after the options.

    Each option's default is shown (:class:`_DefaultShown`), and a line longer than the terminal is wrapped, as
    argparse does; but every line break is kept, and an indented line (an example command, a comment above it) is
    printed exactly as it is typed, so a command can be copied from the help. :class:`CommandHelpFormatter` wraps
    nothing.
    """

    def _fill_text(self, text: str, width: int, indent: str) -> str:
        fill = super()._fill_text
        return "\n".join(indent + line if not line or line[:1].isspace() else fill(line, width, indent)
                         for line in text.splitlines())


def help_description(text: str, command: str) -> str:
    """What ``--help`` prints before the options: ``text``, then where the command's own page is.

    Parameters
    ----------
    text
        What the command does, for the person running it: the runner's module docstring.
    command
        The command's name, ``"windowing"`` for ``python -m riseup.run.windowing``: its card on the
        documentation site is ``reference/commands/<command>.md``.

    Returns
    -------
    str
        ``text``, and two lines giving the page's address (``riseup.docs_site``). ``text`` alone where the
        site has no address.
    """
    text = text.strip()
    url = docs_site.docs_url(f"reference/commands/{command}.md")
    return f"{text}\n\nEvery option and refusal explained, with examples:\n  {url}" if url else text


#: How ``--help`` names the W&B account a run is tracked under: the user's own, which no runner takes.
WANDB_LOGIN: str = "under your own W&B login (wandb login, or the WANDB_API_KEY variable)"


def _build_workers(text: str) -> int:
    """``--workers`` of a store build: a positive whole number, and on Windows no more than a process pool takes."""
    value = positive_int("workers")(text)
    if os.name == "nt" and value > processes.WINDOWS_MAX_POOL_WORKERS:
        raise argparse.ArgumentTypeError(
            f"must be at most {processes.WINDOWS_MAX_POOL_WORKERS} on Windows, whose process pools take no more, "
            f"not {value}")
    return value


def add_workers_argument(parser: argparse.ArgumentParser) -> None:
    """``--workers N`` of the raw-sensor store builds (``io/batch_run.run_batches``' ``workers``), defined once."""
    parser.add_argument(
        "--workers", type=_build_workers, default=1, metavar="N",
        help="Participants computed at once, each in its own process; 1 computes one at a time. It changes only "
             "the speed: the tables are the same bytes whatever N, and a resume may use another N. Each process "
             "holds one participant's recording, so the memory used grows with N; if the computer runs out, run "
             "again with a smaller N and the build resumes.",
    )


#: Plain words for the build settings that no option of the building command sets, as a resume refused for other
#: settings names them (``BuildSettings.names``): the calibration's constants (``calibration.BUILD_SETTINGS``), what a
#: raw-sensor build records of its device (:func:`device_settings`), and the EmbracePlus segment index's own settings,
#: which ``riseup.run.eplus_materialize`` sets when it builds the index. A setting an option sets is named by the
#: option (:func:`option_names`).
SETTING_WORDS: dict[str, str] = {
    "calibration_gravity_band_g": "the band of still windows the calibration fits, in g",
    "calibration_max_gain_difference": "the largest difference from 1 of a gain the calibration applies",
    "calibration_min_fit_hours": "the fewest hours of signal the calibration fits",
    "calibration_apply_fit_above_target": "applying a calibration fit that misses its error target",
    "device": "the device",
    "temp_avg_range_c": "the range of temp_avg kept, in °C",
    "min_temperature_coverage": "the share of an epoch's temperature samples that must lie in that range",
    "raw_signal_temperature_range_c": "the temperature range of the recording check, in °C",
    "index_gap_hours": "the segment index's --gap-hours (riseup.run.eplus_materialize)",
    "index_join_tolerance_days": "the segment index's --join-tolerance-days (riseup.run.eplus_materialize)",
    "index_built_at": "when the segment index was built",
}


def option_names(parser: argparse.ArgumentParser) -> dict[str, str]:
    """Each option's ``dest`` and the option as the user types it: its longest spelling, ``--min-valid-hours-per-day``.

    Examples
    --------
    >>> parser = argparse.ArgumentParser()
    >>> _ = parser.add_argument("-n", "--min-valid-hours-per-day", type=int)
    >>> option_names(parser)
    {'min_valid_hours_per_day': '--min-valid-hours-per-day'}
    """
    return {action.dest: max(action.option_strings, key=len)
            for action in parser._actions if action.option_strings and action.dest != argparse.SUPPRESS
            and action.dest != "help"}


def build_settings(
    runner: str, args: argparse.Namespace, *, constants: t.Mapping[str, t.Any] | None = None, **extra: t.Any
) -> BuildSettings:
    """What this build is made with, for its record (``build_settings.BuildSettings``).

    Every option of ``args`` but :data:`NOT_BUILD_SETTINGS` and retired flags,
    as the runner resolved it, plus ``extra``: a setting the build depends on
    that is not one of its flags (EmbracePlus's index parameters); and
    ``constants``: a method's own constants, which no option of any command sets
    (``calibration.BUILD_SETTINGS``).

    Each setting is given the name a message uses for it (``BuildSettings.names``,
    read only by a resume refused for other settings): the option that sets it, as
    the user types it, from the parser of the command ``riseup.run.<runner>``
    (:func:`option_names`), and :data:`SETTING_WORDS` for the rest. The names are
    neither recorded nor fingerprinted.
    """
    settings = {k: v for k, v in sorted(vars(args).items())
                if k not in NOT_BUILD_SETTINGS and not k.startswith("retired_")}
    settings.update(extra)
    settings.update(constants or {})
    # Every runner that builds tables is the module riseup.run.<runner>. Run as `python -m riseup.run.<runner>` it is
    # `__main__`, not yet imported under its own name, so it is taken from there rather than imported a second time;
    # called from Python (its `build`, a test) it is imported under its name already.
    name = f"riseup.run.{runner}"
    main = sys.modules.get("__main__")
    module = sys.modules.get(name) or (
        main if getattr(getattr(main, "__spec__", None), "name", None) == name else importlib.import_module(name))
    options = option_names(module.build_parser())
    names = {key: options.get(key) or SETTING_WORDS.get(key, key) for key in settings}
    return BuildSettings(runner=runner, settings=settings,
                         unhashed=tuple(sorted(UNHASHED_SETTINGS & set(settings))), constants=tuple(constants or ()),
                         names=names)


def device_settings(device: str, temperature_kind: str | None) -> dict[str, t.Any]:
    """What a raw-sensor build records of its device, beside its options: given to :func:`build_settings` as
    ``constants`` by the ``e4``, ``axivity`` and ``eplus`` commands, with ``calibration.BUILD_SETTINGS``.

    ``device``, the adapter's name for it (its ``compliance.PATHWAY``), and the temperature settings ``temp_avg`` is
    computed with, resolved from the kind of channel the adapter declares (its ``adapt.TEMPERATURE_KIND``):
    ``temp_avg_range_c``, ``min_temperature_coverage`` and ``raw_signal_temperature_range_c``
    (``sensors_extraction.temperature_settings``). The runner passes both, so nothing here imports an adapter. No
    option sets any of them, so as constants they are fingerprinted, and a resume across a change of one is refused
    with "rebuild with --overwrite".

    Examples
    --------
    >>> device_settings("Empatica E4", "skin")["device"], device_settings("Empatica E4", "skin")["temp_avg_range_c"]
    ('Empatica E4', [25.0, 40.0])
    """
    from riseup.preprocessing import sensors_extraction  # imported by the three runners already; not by the others

    return {"device": device, **sensors_extraction.temperature_settings(temperature_kind)}


#: The library the EDA and BVP pipelines wrap (``sensors.eda``, ``sensors.bvp``), installed by the ``e4`` extra and
#: imported only inside them, so a build asking for either is refused up front where it is missing
#: (:func:`refuse_unbuildable`).
NEUROKIT_MODULE: str = "neurokit2"


#: The skin conductance options of the ``e4`` and ``eplus`` commands, each with the setting of
#: ``sensors.eda.epoch_session`` it gives. One definition, read by both commands to build the settings they pass
#: (:func:`eda_settings`) and by :func:`refuse_unbuildable` to check each option by name.
EDA_OPTIONS: dict[str, str] = {
    "--eda-range-us": "eda_range_us",
    "--eda-max-slew": "max_slew_us_per_s",
    "--eda-temperature-range-c": "temperature_range_c",
    "--eda-dilation-s": "dilation_s",
    "--min-eda-segment-s": "min_segment_s",
    "--eda-max-gap-s": "max_gap_s",
    "--scr-amplitude-min-us": "scr_amplitude_min_us",
    "--min-eda-coverage": "min_eda_coverage",
}


def typed(value: t.Any) -> str:
    """A setting's value as a command line types it: ``-1`` for ``-1.0``, ``60 0.05`` for ``(60.0, 0.05)``."""
    if isinstance(value, (tuple, list)):
        return " ".join(typed(v) for v in value)
    if isinstance(value, float) and not isinstance(value, bool):
        short = f"{value:g}"
        return short if float(short) == value or value != value else repr(value)
    return str(value)


def option_refusal(option: str | None, error: Exception | str, *, name: str, value: t.Any) -> str:
    """A check's refusal of a setting, reworded as a command's refusal of the option that gave it.

    The processing's checks name the Python parameter and show the value as Python does (``min_hours must be 0 or
    more, got -1.0``), which a Python caller reads; a command's user typed an option. So the message's leading
    ``name`` is dropped, ``got <value>`` (the value's ``repr``, or as ``str`` shows it) reads ``not <value>`` as the
    command line types it (:func:`typed`), and ``option`` comes first: ``--calibration-min-hours: must be 0 or more,
    not -1``. A message that does not start with ``name`` is kept whole after the option, its value reworded the same
    way, since it then says something other than what the parameter must be (no check today words one so). With
    ``option`` ``None``, the message alone, for argparse to put after the option it names (a ``type=``).
    """
    text = str(error)
    if text.startswith(f"{name} "):
        text = text[len(name) + 1:]
    for shown in dict.fromkeys((repr(value), str(value))):
        if f"got {shown}" in text:
            text = text.replace(f"got {shown}", f"not {typed(value)}", 1)
            break
    return text if option is None else f"{option}: {text}"


def _option_value(args: argparse.Namespace, option: str) -> t.Any:
    """An option's value as a setting takes it: a list of values (``nargs=2``) as a tuple."""
    value = getattr(args, option.lstrip("-").replace("-", "_"))
    return tuple(value) if isinstance(value, list) else value


def eda_settings(args: argparse.Namespace) -> dict[str, t.Any]:
    """The skin conductance settings an ``e4`` or ``eplus`` command passes, from its options (:data:`EDA_OPTIONS`).

    What ``sensors_extraction.extract_epochs`` is given as ``eda_kwargs``, and what each participant's quality record
    states beside the values it produced.
    """
    return {setting: _option_value(args, option) for option, setting in EDA_OPTIONS.items()}


def bvp_settings(args: argparse.Namespace) -> dict[str, t.Any]:
    """The pulse settings an ``e4`` or ``eplus`` command passes, from its options.

    What ``sensors_extraction.extract_epochs`` is given as ``bvp_kwargs``. ``compute_prv`` is read by
    ``extract_epochs`` itself; ``prv_kwargs`` is nested, as ``sensors.bvp.epoch_session`` takes it and forwards it
    both to ``prv.summarise_episode`` and to the quality record, so a threshold set here reaches the record with no
    more wiring. ``--prv-min-window-quality 0`` switches the window-quality rule off, which ``summarise_episode``
    writes ``None``; any other value is passed as it is, and :func:`refuse_unbuildable` has refused one outside 0 to 1.
    """
    quality = args.prv_min_window_quality
    return {
        "hr_range_bpm": tuple(args.hr_range_bpm),
        "compute_quality": not args.no_bvp_quality,
        "compute_prv": not args.no_prv,
        "prv_kwargs": {
            "window_length_s": args.prv_window_length_s,
            "min_window_quality": None if quality == 0 else quality,
        },
    }


def resolve_resample_hz(parser: argparse.ArgumentParser, args: argparse.Namespace) -> None:
    """``--resample-hz`` as the pipeline takes it, in place: ``nominal`` kept, ``off`` as ``None``, a number as a float.

    Shared by the three raw-sensor commands. A text that is neither word nor a number, and a number the re-grid
    cannot use (0 or below, or not finite: ``sensors_extraction.check_epoch_settings``), is refused as bad arguments
    (exit 2), naming the option.
    """
    from riseup.preprocessing import sensors_extraction  # imported by the three runners already; not by the others

    if args.resample_hz == "off":
        args.resample_hz = None
    elif args.resample_hz != sensors_extraction.RESAMPLE_NOMINAL:
        try:
            args.resample_hz = float(args.resample_hz)
        except ValueError:
            parser.error(f"--resample-hz: must be nominal, off or a rate in Hz, not {args.resample_hz}")
    try:
        sensors_extraction.check_epoch_settings(resample_hz=args.resample_hz)
    except ValueError as error:
        parser.error(option_refusal("--resample-hz", error, name="resample_hz", value=args.resample_hz))


def refuse_unbuildable(
    parser: argparse.ArgumentParser, args: argparse.Namespace, *, eda_rates_hz: t.Sequence[float] | None = None
) -> None:
    """Refuse, before any signal is read, raw-sensor build settings that would fail every participant.

    Each of these fails only once a participant's recordings are read, or after their whole pipeline has run, so on
    a cohort it would cost the whole build for nothing, after ``--overwrite`` had cleared the tables. The rules are
    the preprocessing package's own; this calls them once, up front, on the values the command will pass, and
    reports a breach as bad arguments (exit 2), in the option's words (:func:`option_refusal`):

    - ``--sensors`` without ``accelerometer``, which owns the epoch grid, wear and sleep
      (``sensors_extraction.extract_epochs``);
    - ``--sensors`` with ``eda`` or ``bvp`` where NeuroKit2, which processes both (the ``e4`` extra,
      :data:`NEUROKIT_MODULE`), is not installed; a reconciliation (``--reconcile-only``) reads no signal, so it is
      not refused for it;
    - ``--aggregate-to`` that does not coarsen ``--epoch-length-s``
      (``tables.epochs.validate_aggregation_lengths``);
    - a sleep-search window the pipeline cannot stage
      (``sensors.accelerometer.sleep_window.check_day_window``);
    - ``--min-wear-fraction-per-hour`` outside 0 to 1 (``tables.epochs.check_min_valid_fraction``);
    - ``--min-session-hours`` below 0, where the command takes it: no session is shorter, so it would keep every
      session as 0 does, while reading as a gate;
    - every value of an option of the processing that its step refuses whatever the recording
      (``sensors_extraction.check_epoch_settings``, which calls each step's ``check_settings``):
      ``--calibration-min-hours`` below 0; with ``eda``, a skin conductance option (:data:`EDA_OPTIONS`) out of its
      range, ``--eda-max-gap-s`` of 0 or below among them; with ``bvp``, ``--hr-range-bpm`` out of order or with a
      lowest rate of 0, ``--prv-window-length-s`` below 1 and ``--prv-min-window-quality`` below 0 or above 1; and
      ``--eda-temperature-range-c`` out of order whatever the sensors, since the commands also pass it as the skin
      band the wear check compares with;
    - where the device's adapter lists the rates the device records skin conductance at (``eda_rates_hz``: the E4's
      and the EmbracePlus's), ``--eda-max-gap-s`` below one sampling interval at any one of them
      (``timebase.check_max_gap_s`` with ``declared=True``: the plain interval, since the margin a gap is allowed,
      ``timebase.GAP_TOLERANCE_MARGIN``, is for a clock running slow and a tolerance below that interval would spend
      it), and ``--min-eda-segment-s`` keeping stretches too short for NeuroKit2's
      filter at any one of them (``sensors.eda.decompose.check_scr_rate``); the slowest rate is the one that binds
      both, since a participant recorded at it would fail. A session is still checked against the rate measured
      from its own samples once it is read, which may lie a little below the nominal one; there the tolerance is
      held with its margin, so one nominal interval passes a session whose clock runs up to
      ``GAP_TOLERANCE_MARGIN`` slow.

    ``--resample-hz`` is checked as it is read (:func:`resolve_resample_hz`).
    """
    from riseup.preprocessing import rawsignal, sensors_extraction, timebase
    from riseup.preprocessing.sensors.accelerometer import sleep_window
    from riseup.preprocessing.sensors.eda import decompose
    from riseup.preprocessing.tables import epochs

    from riseup.preprocessing.sensors import checks

    sensors = getattr(args, "sensors", None)
    if sensors is not None and rawsignal.MODALITY_ACCELEROMETER not in sensors:
        parser.error(f"--sensors: must include {rawsignal.MODALITY_ACCELEROMETER}, not {typed(sensors)}: it sets "
                     "the epoch grid, wear and sleep, so a build without it fails for every participant")
    needs_neurokit = [s for s in (rawsignal.MODALITY_EDA, rawsignal.MODALITY_BVP) if s in (sensors or ())]
    if (needs_neurokit and not getattr(args, "reconcile_only", False)
            and importlib.util.find_spec(NEUROKIT_MODULE) is None):
        need = "needs" if len(needs_neurokit) == 1 else "need"
        parser.error(f"--sensors: {' and '.join(needs_neurokit)} {need} NeuroKit2, which is not installed, so every "
                     "participant would fail: install the e4 extra (riseup[e4]), or pass "
                     f"--sensors {rawsignal.MODALITY_ACCELEROMETER}")
    if args.aggregate_to != epochs.NO_AGGREGATE:
        try:
            epochs.validate_aggregation_lengths(args.epoch_length_s, int(args.aggregate_to))
        except ValueError:
            parser.error(f"--aggregate-to: must be longer than --epoch-length-s and a whole multiple of it, not "
                         f"{args.aggregate_to} with --epoch-length-s {args.epoch_length_s}: the hourly table "
                         "coarsens the epochs, and never refines them")
    try:
        sleep_window.check_day_window((args.day_window_base, args.day_window_period))
    except ValueError as error:
        base = str(error).startswith(sleep_window.DAY_WINDOW_BASE_WORDS)
        parser.error(option_refusal(
            "--day-window-base" if base else "--day-window-period", error,
            name=sleep_window.DAY_WINDOW_BASE_WORDS if base else sleep_window.DAY_WINDOW_PERIOD_WORDS,
            value=args.day_window_base if base else args.day_window_period))
    try:
        epochs.check_min_valid_fraction(args.min_wear_fraction_per_hour, name="min_wear_fraction_per_hour")
    except ValueError as error:
        parser.error(option_refusal("--min-wear-fraction-per-hour", error, name="min_wear_fraction_per_hour",
                                    value=args.min_wear_fraction_per_hour))
    if getattr(args, "min_session_hours", None) is not None:
        try:
            checks.check_number("min_session_hours", args.min_session_hours, at_least=0)
        except (TypeError, ValueError) as error:
            parser.error(option_refusal("--min-session-hours", error, name="min_session_hours",
                                        value=args.min_session_hours))

    def refuse(option: str, name: str, value: t.Any, **settings: t.Any) -> None:
        """Refuse ``option`` where the processing refuses the settings it gives, ``name`` being ``value``'s."""
        try:
            sensors_extraction.check_epoch_settings(epoch_length_s=args.epoch_length_s, **settings)
        except (TypeError, ValueError) as error:
            parser.error(option_refusal(option, error, name=name, value=value))

    accelerometer = (rawsignal.MODALITY_ACCELEROMETER,)
    refuse("--calibration-min-hours", "min_hours", args.calibration_min_hours,
           calibration_kwargs={"min_hours": args.calibration_min_hours})
    if rawsignal.MODALITY_EDA in (sensors or ()):
        eda = eda_settings(args)
        for option, setting in EDA_OPTIONS.items():
            refuse(option, setting, eda[setting],
                   sensors=(*accelerometer, rawsignal.MODALITY_EDA), eda_kwargs={setting: eda[setting]})
        # The gap tolerance and the shortest stretch are checked at every rate the device records skin conductance at
        # (the adapter's list), slowest first, since the slowest binds both: its sampling interval is the longest, and
        # a stretch of so many seconds holds the fewest samples there. A value that would fail the participants
        # recorded at one rate is refused now, not once their sessions are read.
        rates = sorted(set(eda_rates_hz or ()))

        def declared(rate: float) -> str:
            """The rates the device records skin conductance at, and, where there are several, that ``rate`` fails."""
            if len(rates) == 1:
                return f"this device records skin conductance at {rates[0]:g} Hz"
            return (f"this device records skin conductance at {', '.join(f'{r:g}' for r in rates[:-1])} or "
                    f"{rates[-1]:g} Hz, and a session recorded at {rate:g} Hz would fail")

        for rate in rates:
            try:
                timebase.check_max_gap_s(eda["max_gap_s"], fs=rate, declared=True)
            except ValueError as error:
                parser.error(option_refusal("--eda-max-gap-s", error, name="max_gap_s", value=eda["max_gap_s"])
                             + f"; {declared(rate)}")
        for rate in rates:
            try:
                decompose.check_scr_rate(rate, min_segment_s=eda["min_segment_s"])
            except ValueError as error:
                parser.error(option_refusal("--min-eda-segment-s", error, name="min_segment_s",
                                            value=eda["min_segment_s"])
                             + f"; {declared(rate)}")
    if hasattr(args, "eda_temperature_range_c"):
        # The e4 and eplus commands pass the skin band of rule 3 (checked above with eda) as the wear check's band too.
        band = _option_value(args, "--eda-temperature-range-c")
        refuse("--eda-temperature-range-c", "skin_temperature_range_c", band, skin_temperature_range_c=band)
    if rawsignal.MODALITY_BVP in (sensors or ()):
        bvp = bvp_settings(args)
        prv = bvp["prv_kwargs"]
        for option, name, value, settings in (
            ("--hr-range-bpm", "hr_range_bpm", bvp["hr_range_bpm"], {"hr_range_bpm": bvp["hr_range_bpm"]}),
            ("--prv-window-length-s", "window_length_s", prv["window_length_s"],
             {"prv_kwargs": {"window_length_s": prv["window_length_s"]}}),
            ("--prv-min-window-quality", "min_window_quality", prv["min_window_quality"],
             {"prv_kwargs": {"min_window_quality": prv["min_window_quality"]}}),
        ):
            refuse(option, name, value, sensors=(*accelerometer, rawsignal.MODALITY_BVP), bvp_kwargs=settings)


#: Flags no runner takes any more, each with the reason a command naming one is refused: none today. To retire a flag,
#: give it an entry here, and in each runner that took it call :func:`add_retired_flags` in place of the option and
#: return 2 on :func:`retired_flag_refusal`.
RETIRED_FLAGS: dict[str, str] = {}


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


def _run_again(args: t.Any) -> str:
    """"run the same command again", and "without --overwrite" where the command was given it (it would start over)."""
    return "run the same command again" + (" without --overwrite" if getattr(args, "overwrite", False) is True else "")


def out_of_memory_words(args: t.Any = None, detail: str = "", *, name: str | None = None,
                        own_words: str | None = None) -> str:
    """What a run that ran out of memory prints: what happened, and what to do, in plain words.

    The next steps name only the options ``args`` (the runner's parsed
    arguments) has: ``--participants`` and ``--workers``.
    Running the same command again is said to continue where the run stopped
    only for a runner of :data:`RESUMING_RUNNERS`, whose steps then name no
    option its resume refuses (:data:`PLAN_OPTIONS`): only ``--workers``. Any
    other runner is told to run the command again.

    Parameters
    ----------
    args : argparse.Namespace, optional
        The runner's arguments; ``None`` (not parsed yet) names no option.
    detail : str
        What the error said (an allocation's size), shown in brackets when given.
    name : str, optional
        The runner's name (``"e4"``), which says whether its run resumes; ``None`` claims no resume.
    own_words : str, optional
        What to do, in the runner's own words, in place of the shared next steps: for a runner whose stopped run
        leaves what the same command refuses (``riseup.run.demo``).
    """
    said = f" ({detail})" if detail else ""
    if own_words is not None:
        return f"this computer ran out of memory, and the run stopped{said}. {own_words}"
    resumes = name in RESUMING_RUNNERS
    steps = [words for dest, words in _SMALLER_STEPS.items()
             if args is not None and hasattr(args, dest) and not (resumes and dest in PLAN_OPTIONS)]
    smaller = f"; or ask for less at once: {', '.join(steps)}" if steps else ""
    again = (f"{_run_again(args)}: what was written is kept, and it continues where it stopped"
             if resumes else "run the command again")
    return (f"this computer ran out of memory, and the run stopped{said}. Close other programs and {again}{smaller}; "
            "or run it on a computer with more memory.")


#: How :func:`stopped_words` names each way a run is stopped: Ctrl-C (:data:`EXIT_INTERRUPTED`), or a stop request
#: (:data:`EXIT_STOPPED`: the dashboard's Stop button, or SIGTERM from anything else).
_STOPPED_BY: dict[int, str] = {
    EXIT_INTERRUPTED: "interrupted (Ctrl-C)",
    EXIT_STOPPED: "asked to stop (the dashboard's Stop button, or a termination signal)",
}


def stopped_words(code: int, args: t.Any = None, *, name: str | None = None, own_words: str | None = None) -> str:
    """The one line a stopped run prints: how it was stopped, and what to do next.

    Parameters
    ----------
    code : int
        :data:`EXIT_INTERRUPTED` or :data:`EXIT_STOPPED`.
    args : argparse.Namespace, optional
        The runner's arguments: a run given ``--overwrite`` is told to run again without it.
    name : str, optional
        The runner's name: a runner of :data:`RESUMING_RUNNERS` is told that the same command continues where it
        stopped; any other is told nothing more.
    own_words : str, optional
        What to do, in the runner's own words, in place of that (``riseup.run.demo``).
    """
    line = f"Stopped: {_STOPPED_BY.get(code, 'stopped')}."
    if own_words is not None:
        return f"{line} {own_words}"
    if name in RESUMING_RUNNERS:
        return f"{line} What was written is kept: {_run_again(args)} and it continues where it stopped."
    return line


#: What every raw-sensor runner's participant-subset options say in ``--help`` (:func:`already_complete_words`).
SUBSET_STORE_HELP: str = ("Tables built for some participants only count as complete: a later run without "
                          "--overwrite adds no one (exit 3), and --overwrite rebuilds them for those it names.")


def already_complete_words(root: t.Any, participants: t.Sequence[str], *, recorded: str,
                           unrecorded: t.Sequence[str] = ()) -> str:
    """What a raw-sensor build's exit-3 message says after "already holds an epoch table": how to add participants.

    A store built for some participants only (``--participants``) is complete,
    so a later run without ``--overwrite`` exits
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
        The runner's option ``dest`` naming participants, recorded in the build settings (``"participants"``; an
        earlier version's record may hold its old name, ``build_settings.recorded_setting``).
    unrecorded : sequence of str
        The runner's other options that pick a subset and are not recorded (``"--limit"``).
    """
    from riseup.preprocessing.io import canonical

    flag = "--" + recorded.replace("_", "-")
    build = canonical.read_build_record(root) or {}
    named = recorded_setting(build.get("settings"), recorded)
    if named:
        built, now = {str(p) for p in named}, {str(p) for p in participants}
        missing = now - built
        if not missing:
            return "Pass --overwrite to rebuild the tables."
        if built <= now:
            return (f"These tables were built for {len(built):,} of the {len(now):,} participants ({flag}): tables "
                    "built for some participants count as complete, so to add the others, rebuild them with "
                    "--overwrite.")
        return (f"These tables were built for {len(built):,} participant(s) ({flag}), and {len(missing):,} of the "
                f"{len(now):,} this command would process are not in them: tables built for some participants count "
                "as complete, so to add them, rebuild them with --overwrite.")
    options = " or ".join([flag, *unrecorded])
    return ("Pass --overwrite to rebuild the tables. Tables built for some participants only (" + options + ") count as "
            "complete too: to add the others, rebuild them with --overwrite.")


#: What a build's runner prints when it closes the record of a build that had written every table
#: (:func:`close_written_build`).
BUILD_CLOSED_WORDS: str = (
    "\nThe build that wrote these tables had stopped before it recorded itself as finished. It is now recorded as "
    "finished, and no table changed.\nAn experiment's id includes the tables' build, so experiments run on this "
    "dataset from now on get new ids, and their models are fitted again.")


#: What it prints, with the reason, when the record stays open.
BUILD_STILL_OPEN: str = "\nThe last build of these tables is still recorded as unfinished."


def close_written_build(root: t.Any, epoch_lengths: t.Iterable[int], *, command: str, settings: BuildSettings,
                        optional_tables: tuple[str, ...] = (), filesystem: t.Any = None,
                        rates: t.Callable[[t.Any], t.Mapping[str, t.Any]] | None = None) -> None:
    """``canonical.close_written_build``, for a runner refusing a complete store (exit 3): says that the last build's
    open record is closed, or why it stays open. Nothing is said or written where no record is open.

    ``rates`` is what a raw-sensor runner passes (``io.batch_run.recorded_rates``): read from the store's quality
    records only when a record is open, so the closed record holds the sampling rates the build's own end would
    have recorded. ``None`` (the default, ``riseup.run.aou``'s) writes the record as before."""
    from riseup.preprocessing.io import canonical

    last = canonical.last_build(root, filesystem=filesystem)
    if not last.unfinished:
        return
    why_open = canonical.close_written_build(root, last, epoch_lengths, command=command, settings=settings,
                                             optional_tables=optional_tables, filesystem=filesystem,
                                             **(rates(root) if rates is not None else {}))
    print(BUILD_CLOSED_WORDS if why_open is None else f"{BUILD_STILL_OPEN} {why_open}")


def _outcome_record(name: str, exit_code: int) -> dict[str, t.Any]:
    """The run's outcome: what :func:`_write_outcome` writes and :func:`call` returns."""
    return {
        "runner": name,
        "command": _command,
        "exit_code": int(exit_code),
        "finished_utc": _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds"),
        "peak_rss_bytes": processes.peak_rss_bytes(),
        **_outcome,
    }


def _write_outcome(name: str, exit_code: int) -> None:
    target = os.environ.get(RESULT_ENV)
    if not target:
        return
    record = _outcome_record(name, exit_code)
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
    *,
    from_python: bool = False,
    stopped: str | None = None,
    out_of_memory: str | None = None,
) -> int:
    """Parse, run, turn the shared outcomes (a live marker, a settings mismatch, a model run that could not register
    on its dataset folder or write where its results go, out of memory, a stop) into exit codes, and record the
    outcome. Every warning raised meanwhile is printed as one plain line (:func:`plain_warning`), among them a model
    run's on a dataset folder it cannot write, which it reads unregistered (``run_marker.NotRegistered``).
    On macOS the worker processes the run starts return the memory they free (``io.processes.return_freed_memory``,
    set in this process's environment, which they inherit, unless the user set it; the runner's own process keeps
    what it started with, since the allocator reads the setting only at a process's start).

    A stop, Ctrl-C or a stop request, is said in one line (:func:`stopped_words`) once the run has unwound through
    its ``finally`` blocks, and ends with :data:`EXIT_INTERRUPTED` or :data:`EXIT_STOPPED`; running out of memory,
    in one sentence (:func:`out_of_memory_words`), with :data:`EXIT_OUT_OF_MEMORY`. ``stopped`` and
    ``out_of_memory`` are a runner's own words for what to do after either, where the shared ones would be wrong.

    ``from_python`` is :func:`call`'s: the process is the caller's (a notebook's kernel, a script), so it is left as
    it was found. Its output streams keep their encoding, and no stop handler is installed, so a stop is the
    caller's own (an interrupt, which unwinds through ``finally`` and removes the marker as a stop does). Ctrl-C then
    prints its line and is raised again as the ``KeyboardInterrupt`` it is."""
    global _command
    if not from_python:
        _utf8_output()
    words = sys.argv[1:] if argv is None else list(argv)
    _command = f"python -m riseup.run.{name} {shlex.join(words)}".rstrip()
    _outcome.clear()
    if not from_python:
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
    except run_marker.CannotRegister as exc:  # a model run that cannot register, or write its results: one line
        print(f"\nREFUSED: {exc}", file=sys.stderr)
        code = 1
    except BuildSettingsMismatch as exc:
        print(f"\nREFUSED: {exc}", file=sys.stderr)
        code = 1
    except processes.MemoryCeiling as exc:  # an estimate over a ceiling the run was given: a refusal, not a shortage
        print(f"\nREFUSED: {exc}", file=sys.stderr)
        code = 1
    except MemoryError as exc:  # an allocation the computer could not make: said plainly, never a traceback
        print(f"\nOUT OF MEMORY: {out_of_memory_words(args, str(exc), name=name, own_words=out_of_memory)}",
              file=sys.stderr)
        report(**{OUT_OF_MEMORY_KEY: True})
        code = EXIT_OUT_OF_MEMORY
    except KeyboardInterrupt:  # Ctrl-C, once every `finally` has run: one line, never a traceback
        code = EXIT_INTERRUPTED
        print(f"\n{stopped_words(code, args, name=name, own_words=stopped)}", file=sys.stderr)
        if from_python:  # the caller's own interrupt: it stops the caller's code too
            raise
    except SystemExit as exc:  # a stop, or argparse refusing the arguments
        code = exc.code if isinstance(exc.code, int) else 1
        if code == EXIT_STOPPED:
            print(f"\n{stopped_words(code, args, name=name, own_words=stopped)}", file=sys.stderr)
        raise
    finally:
        warnings.formatwarning = formatwarning
        if freed_for_workers:
            os.environ.pop(processes.MALLOC_LARGE_CACHE_ENV, None)
        _write_outcome(name, code)
    return code


# --------------------------------------------------------------------------
# A command called from Python
# --------------------------------------------------------------------------

#: What each shared exit code means, in the words :class:`CommandError` uses.
_EXIT_MEANINGS: dict[int, str] = {
    1: "refused, or not finished",
    EXIT_BAD_OPTIONS: "bad options",
    EXIT_RUN_IN_PROGRESS: "another run is writing this dataset folder",
    EXIT_OUT_OF_MEMORY: "the computer ran out of memory",
    EXIT_STOPPED: "stopped",
}

#: How many of the last lines a command printed a :class:`CommandError` quotes.
_TAIL_LINES: int = 20


class CommandError(RuntimeError):
    """The error raised when a command run from Python does not finish.

    The commands that process raw recordings can be run from Python, each
    through its ``build`` function (``riseup.run.e4.build`` and the others
    listed under See Also). In a terminal, a command reports how it ended
    with an *exit code*, a small number that is 0 when all went well. From
    Python, a run that went well returns a summary instead, and a run that
    did not raises this error, which carries the exit code and the reason.
    Import it with ``from riseup.run import CommandError``, and catch it
    where your code should carry on after a refused run, or should report
    the reason in its own words.

    The error's message, ``str(error)``, gives the run as a command line,
    the exit code with its meaning in words, and the last lines the command
    printed (at most 20), which say why it stopped. The command printed
    those lines as it ran, so they are on your screen already; the message
    repeats them so that the reason stays with the error, in a log file or
    when the call was made in another process. One refusal is made before
    the command runs, and has a message of its own: that of a script's call
    outside ``if __name__ == "__main__":`` (see ``exit_code`` 2), which
    names the script, the line of the call and what to change.

    This error is raised for the ways of ending that a command provides
    for. An error the command did not expect is raised as itself. A run you
    interrupt (Ctrl-C, or a notebook's Stop) prints one line saying that it
    stopped and what to do, then raises ``KeyboardInterrupt``, as Python
    does; a table build keeps what it wrote, and the same call resumes it.

    Attributes
    ----------
    exit_code : int
        The exit code the same command would have ended with in a terminal:

        - 1: the run was refused, or it stopped before the end. The dataset
          folder does not fit the device's layout, there was nobody to
          process, a participant's processing failed, every participant
          was left out by design, or a build that was being resumed met
          different settings or software versions.
        - 2: the options were refused (a value the command does not accept,
          a required option left out, an option that needs a library that
          is not installed); or a script called ``build`` on several
          processes outside ``if __name__ == "__main__":``.
        - 4: another run is writing the same dataset folder.
        - 6: the computer ran out of memory, while a participant was
          processed or while the tables were written. It is also the exit
          code when a worker process of a table build ends without
          finishing, which most often has the same cause. A table build
          stopped this way keeps what it wrote, and the same call resumes it.

        A run that ends with 0, or with 3 (the folder already held the
        tables, and nothing was built), raises nothing: ``build`` returns
        its summary.
    outcome : dict
        The summary ``build`` would have returned, as far as the run got.
        It holds ``command`` (the run as a command line), ``exit_code``,
        ``runner`` (the command's name), ``finished_utc`` and
        ``peak_rss_bytes``. When the exit code is 6 it also holds
        ``out_of_memory``, which is ``True``.

        When a table build went through its participants and then ended
        with exit code 1, because a participant's processing failed or
        because every participant was left out by design, the outcome also
        holds ``n_written``, ``refused``, ``failed`` (each participant
        whose processing failed, with the error's message), ``complete``
        (``False``), ``n_batches`` and ``n_batches_pending``. The ``build``
        functions describe these keys under Returns. A run that ended
        earlier, or with another exit code, holds none of them.

        When a script's call was refused for being outside
        ``if __name__ == "__main__":``, nothing ran, and the outcome holds
        only ``command`` and ``exit_code``.

    See Also
    --------
    - ``riseup.run.e4.build``: process Empatica E4 recordings.
    - ``riseup.run.axivity.build``: process Axivity recordings.
    - ``riseup.run.eplus_materialize.build``: index Empatica EmbracePlus
      recordings, the step before ``riseup.run.eplus.build``.
    - ``riseup.run.eplus.build``: process Empatica EmbracePlus recordings.

    Examples
    --------
    The example uses a demo dataset of four invented people that holds
    canonical tables and no recordings. Make it first, in a terminal:

    ```bash
    python -m riseup.run.demo --data-root riseup-demo-longitudinal --kind longitudinal --participants 4
    ```

    Asked to process it as a folder of Empatica E4 recordings, the command
    checks the folder, prints what it found, and refuses. The error is
    caught and kept:

    >>> from riseup.run import CommandError, e4
    >>> try:
    ...     e4.build("riseup-demo-longitudinal")
    ... except CommandError as error:
    ...     caught = error
    Checking riseup-demo-longitudinal against the Empatica E4 adapter: FAILS (1 problem(s))
      [ok  ] dataset_description.json: declares Acronym "demo_longitudinal", TabularFileFormat "parquet" and DeploymentRegime "continuous".
      [FAIL] sourcedata/: no sourcedata/ under riseup-demo-longitudinal

    The three lines above are the command's own. The error holds the exit
    code and the run as a command line, and its message quotes those three
    lines:

    >>> caught.exit_code
    1
    >>> caught.outcome["command"]
    'python -m riseup.run.e4 --data-root riseup-demo-longitudinal'
    >>> print(caught)
    python -m riseup.run.e4 --data-root riseup-demo-longitudinal stopped with exit code 1 (refused, or not finished). It printed last:
    Checking riseup-demo-longitudinal against the Empatica E4 adapter: FAILS (1 problem(s))
      [ok  ] dataset_description.json: declares Acronym "demo_longitudinal", TabularFileFormat "parquet" and DeploymentRegime "continuous".
      [FAIL] sourcedata/: no sourcedata/ under riseup-demo-longitudinal
    """

    def __init__(self, message: str, *, exit_code: int, outcome: dict[str, t.Any]) -> None:
        super().__init__(message)
        self.exit_code = exit_code
        self.outcome = outcome

    def __reduce__(self) -> tuple:
        # Pickled whole, so a pool running builds (joblib, concurrent.futures) hands the reason back.
        return _command_error, (str(self), self.exit_code, self.outcome)


def _command_error(message: str, exit_code: int, outcome: dict[str, t.Any]) -> CommandError:
    return CommandError(message, exit_code=exit_code, outcome=outcome)


class _Tail:
    """A text stream that passes everything to ``stream`` and keeps its last lines."""

    def __init__(self, stream: t.TextIO, lines: list[str]) -> None:
        self._stream = stream
        self._lines = lines
        self._partial = ""

    def write(self, text: str) -> int:
        try:
            self._stream.write(text)
        except UnicodeEncodeError:  # a stream in a code page lacking a character the runner prints (``├──``)
            encoding = getattr(self._stream, "encoding", None) or "ascii"
            self._stream.write(text.encode(encoding, "backslashreplace").decode(encoding))
        # A progress bar redraws with a carriage return: only what follows the last one is on screen.
        pieces = (self._partial + text).split("\n")
        self._partial = pieces.pop().rsplit("\r", 1)[-1]
        self._lines.extend(p.rsplit("\r", 1)[-1] for p in pieces)
        del self._lines[:-_TAIL_LINES]
        return len(text)

    def flush(self) -> None:
        self._stream.flush()

    def last(self) -> str:
        """The last lines written to either stream sharing this one's list, the line still being written included."""
        return "\n".join([*self._lines, self._partial][-_TAIL_LINES:]).strip()

    def __getattr__(self, name: str) -> t.Any:  # isatty, encoding, fileno: the stream's own
        return getattr(self._stream, name)


def options_argv(name: str, parser: argparse.ArgumentParser, options: t.Mapping[str, t.Any]) -> list[str]:
    """The command-line words for ``options``, keyword arguments named as the parser's options are.

    Each key is an option's name with its dashes as underscores (``epoch_length_s``
    for ``--epoch-length-s``). An on/off option takes ``True`` (given) or ``False``
    (left out); an option taking several values takes any collection of them (a
    list, a tuple, a pandas Series, a NumPy array), or one string for a single
    value; an option taking one value takes one value, written as text. ``None`` leaves
    out an option whose default is ``None``; the parser decides everything else,
    so a value it would refuse on the command line is refused the same way.

    Raises
    ------
    TypeError
        A key the command has no option for, an on/off option given anything but
        ``True`` or ``False``, a collection given to an option taking one value, or
        ``None`` for an option with another default.
    """
    actions = {a.dest: a for a in parser._actions  # noqa: SLF001 -- argparse exposes no public iterator
               if a.option_strings and a.help != argparse.SUPPRESS and a.dest != "help"}
    unknown = sorted(set(options) - set(actions))
    if unknown:
        raise TypeError(f"riseup.run.{name} takes no option {', '.join(map(repr, unknown))}; its options are "
                        f"{', '.join(sorted(actions))}")
    words: list[str] = []
    for dest, value in options.items():
        action = actions[dest]
        flag = action.option_strings[-1]
        if action.nargs == 0:
            if not isinstance(value, bool):
                raise TypeError(f"{dest} is on or off: give True or False, not {value!r}")
            if value != action.default:
                words.append(flag)
            continue
        if value is None:
            if action.default is not None:
                raise TypeError(f"{dest}=None: give a value ({flag} defaults to {action.default!r})")
            continue
        several = action.nargs in ("*", "+") or isinstance(action.nargs, int)
        one = isinstance(value, (str, bytes, os.PathLike)) or not isinstance(value, collections.abc.Iterable)
        if not one and not several:
            raise TypeError(f"{dest} takes one value, not {value!r}")
        words += [flag, *(_word(v) for v in ([value] if one else list(value)))]
    return words


def _word(value: t.Any) -> str:
    return os.fspath(value) if isinstance(value, os.PathLike) else str(value)


def _unguarded_script_line(workers: t.Any) -> int | None:
    """The line of the running script that calls a build on several processes outside ``if __name__ == "__main__":``.

    A process pool started by *spawn* (the default on macOS and Windows, and
    *forkserver* on Linux from Python 3.14) starts each worker by importing the
    script that is running, so an unguarded call is made again in every worker,
    which finds the folder's run marker held: the build stops, and its broken
    pool reads as the computer running out of memory. Found before anything
    runs, from the outermost frame of the script's own code and the script's
    source; ``None`` when the call is guarded, the run takes one process, the
    pool forks, or there is no script (a notebook, ``python -c``).
    """
    try:
        if workers is not None and int(workers) <= 1:
            return None
    except (TypeError, ValueError):  # not a number: the parser refuses it
        return None
    # Read without fixing it: asking with allow_none=False would set the method for the caller's whole process.
    method = multiprocessing.get_start_method(allow_none=True) or multiprocessing.get_all_start_methods()[0]
    if method == "fork":
        return None
    script = getattr(sys.modules.get("__main__"), "__file__", None)
    if not script:
        return None
    try:
        script_path = Path(script).resolve()
    except (OSError, ValueError):
        return None
    # Only a frame running the script's own file counts: `__main__` can name another file than the one that made
    # the call (a test harness that installs its own `__main__`), and a line of one file read against another's
    # source would be a false refusal.
    frame, line = sys._getframe(1), None  # noqa: SLF001 -- the one way to see who called
    while frame is not None:
        if frame.f_code.co_name == "<module>" and frame.f_globals.get("__name__") == "__main__":
            try:
                if Path(frame.f_code.co_filename).resolve() == script_path:
                    line = frame.f_lineno
            except (OSError, ValueError):
                pass
        frame = frame.f_back
    if line is None:
        return None
    try:
        tree = ast.parse(Path(script).read_text(encoding="utf-8"))
    except (OSError, SyntaxError, ValueError):
        return None
    for node in ast.walk(tree):
        if (isinstance(node, ast.If) and isinstance(node.test, ast.Compare)
                and "__name__" in ast.unparse(node.test) and "__main__" in ast.unparse(node.test)
                and node.body[0].lineno <= line <= (node.body[-1].end_lineno or line)):
            return None
    return line


def call(
    name: str,
    run: t.Callable[[t.Any], int],
    get_args: t.Callable[[list[str] | None], t.Any],
    build_parser: t.Callable[[], argparse.ArgumentParser],
    options: t.Mapping[str, t.Any],
) -> dict[str, t.Any]:
    """Run the command ``python -m riseup.run.<name>`` in this process, its options given as keyword arguments.

    The runner's own ``run`` and ``get_args`` do the work, after
    :func:`options_argv` has written ``options`` as the command line, so a
    command and its call from Python check the same things, write the same
    files and record the same build. What the command prints is printed, and
    the process is left as it was found (``run_main``'s ``from_python``).

    Returns
    -------
    dict
        The run's outcome: ``exit_code`` (0 done; :data:`EXIT_ALREADY_COMPLETE`
        when the folder already held what was asked and nothing was written),
        ``command`` (the same run as a command line), and what the runner
        recorded (a build: who was written, refused and failed).

    Raises
    ------
    TypeError
        An option the command does not have, or a value of the wrong kind
        (:func:`options_argv`).
    CommandError
        The command did not finish: any exit code but 0 and
        :data:`EXIT_ALREADY_COMPLETE`; or a script calls it on several
        processes outside ``if __name__ == "__main__":``
        (:func:`_unguarded_script_line`). An error the runner did not expect (a
        defect) is raised as itself.
    """
    global _command
    parser = build_parser()
    argv = options_argv(name, parser, options)
    workers = options.get("workers", next((a.default for a in parser._actions if a.dest == "workers"), 1))  # noqa: SLF001
    line = _unguarded_script_line(workers)
    if line is not None:
        command = f"python -m riseup.run.{name} {shlex.join(argv)}"
        raise CommandError(
            f"riseup.run.{name}.build on several processes (workers={workers}) is called at line {line} of "
            f"{sys.modules['__main__'].__file__}, outside an `if __name__ == \"__main__\":` block. Each worker "
            "process starts by running the script again, so the build would start again in every worker. Put the "
            "call (and what follows it) under `if __name__ == \"__main__\":`, or pass workers=1.",
            exit_code=2, outcome={"command": command, "exit_code": 2})
    lines: list[str] = []
    out, err = _Tail(sys.stdout, lines), _Tail(sys.stderr, lines)
    before = _command
    try:
        try:
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                code = run_main(name, run, get_args, argv, from_python=True)
        except SystemExit as exc:  # the parser refused the options (it exits 2), or a stop
            code = exc.code if isinstance(exc.code, int) else 1
        outcome = _outcome_record(name, code)
    finally:
        _command = before  # a runner run directly afterwards in this process names its own command
    if code in (0, EXIT_ALREADY_COMPLETE):
        return outcome
    said = err.last()
    if code == 2 and "error: " in said:  # the parser's usage block says nothing its error line does not
        said = "error: " + said.rsplit("error: ", 1)[1]
    raise CommandError(
        f"{outcome['command']} stopped with exit code {code} ({_EXIT_MEANINGS.get(code, 'did not finish')})"
        + (f". It printed last:\n{said}" if said else ""),
        exit_code=code, outcome=outcome)
