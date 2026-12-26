#!/usr/bin/env python
"""Index a folder of Empatica EmbracePlus recordings, before processing them.

Opens every recording once, cuts the files of each participant code and band
into sessions (--gap-hours), matches each session to a visit of the
participants file (--join-tolerance-days), and writes what it found under
cache/, which python -m riseup.run.eplus reads. It copies no signal and writes
no canonical table. Run it once, and again with --overwrite when recordings
arrive or the participants file changes.

examples:
  # List the files and say what state the index is in; write nothing.
  python -m riseup.run.eplus_materialize --data-root my-study --gap-hours 6 --join-tolerance-days 7 --dry-run

  # Build the index (6 and 7 stand for your study's own values).
  python -m riseup.run.eplus_materialize --data-root my-study --gap-hours 6 --join-tolerance-days 7

  # Build it again, after files arrived or the participants file changed.
  python -m riseup.run.eplus_materialize --data-root my-study --gap-hours 6 --join-tolerance-days 7 --overwrite
"""

# For developers (the docstring above is the command's --help description, shown as written):
#
# The driver for ``datasets/eplus/materialize``, the step that makes the recordings
# cheap to read. It runs **once per project** and is resumable: a code's part
# exists only once that code was decoded to completion, so a killed run picks up
# at the code it died on.
#
#     inventory     one listing of sourcedata/, no file opened -> the byte volume
#         |
#     scan          decode every pending code's Avro files in a process pool,
#         |         one part per code under cache/segments/parts/
#     cut           deployments from the data's own contiguity   (--gap-hours)
#         |
#     join          participants.parquet onto the deployments     (--join-tolerance-days)
#         |
#     manifest      cache/_MANIFEST, written last from what was actually written
#
# The two value parameters are **required and have no default**, because each
# decides what a row *is*: the cut threshold decides how many deployments exist
# and the join tolerance decides whose they are. Both are recorded in the
# manifest, and an index built with other values reads as STALE and is refused
# rather than reused -- rebuild it deliberately with ``--overwrite``. So does an
# index built from another listing of the root (a file count that differs) or
# against another participants file (its bytes' hash differs).
#
# The byte volume is stated before the decode and is **not** refused: the scan
# reads the whole root by design, and this is a local root, not cloud storage.
#
# Exit codes: 0 built (or a ``--dry-run``/``--status`` finished), 1 refused (the
# folder or its participants file is unusable, or the index is STALE: rerun with
# ``--overwrite``), 2 bad arguments (a missing ``fastavro`` included, before
# anything is cleared), ``_entry.EXIT_ALREADY_COMPLETE`` the index is current and
# nothing was asked to change, 4 another run holds the folder, 6 out of memory
# (a decode worker that dies included: ``batch_run.WorkerDied``).


import argparse
import os
import sys
import typing as t
from pathlib import Path

from riseup.preprocessing.io import run_marker
from riseup.run import _entry
from riseup.preprocessing import schema
from riseup.preprocessing.datasets import get_root_check
from riseup.preprocessing.datasets.eplus import materialize
from riseup.preprocessing.io import batch_run, budget
from riseup.viz.words import plural


def print_inventory(inv: materialize.Inventory) -> None:
    """The byte statement, before anything is read."""
    print(
        f"  raw-data files   : {len(inv.files):,} Avro, {budget.human(inv.n_bytes)} on disk, "
        f"{plural(len(inv.codes), 'code')}\n"
        f"  not indexed      : {inv.n_ignored:,} biomarker or metadata file(s) of Empatica's export; "
        f"{len(inv.stray)} stray file(s) under raw_data/; "
        f"{plural(len(inv.biomarker_only_dirs), 'biomarker-only directory', 'biomarker-only directories')}"
    )
    for path in inv.stray[:5]:
        print(f"      stray: {path}")


def _sessions_column(n: int) -> str:
    """``n`` sessions for a row of the per-state table: the count right-aligned and its word left-aligned
    (``viz.words.plural``: ``1 session``, ``2 sessions``), so the rows stay in columns whatever the count."""
    count, _, word = plural(n, "session").partition(" ")
    return f"{count:>5} {word:<8}"


def print_summary(summary: dict) -> None:
    report = summary["report"]
    print(
        f"\n  {plural(summary['n_segments'], 'segment row')} over {plural(summary['n_files'], 'file')} "
        f"({summary['n_codes_scanned']} of {plural(summary['n_codes'], 'code')} decoded this run)\n"
        f"  {plural(summary['n_deployments'], 'session')} with --gap-hours {report['gap_hours']:g} and "
        f"--join-tolerance-days {report['join_tolerance_days']:g}:"
    )
    for state, row in report["deployments"].items():
        print(
            f"    {state:<17} {_sessions_column(row['n_deployments'])}     "
            f"{budget.human(row['n_bytes']):>10}  {row['hours']:>9.1f} h  "
            f"{row['n_ge_24h']:>4} of >=24 h"
        )
    print(
        f"  participants file: {plural(report['n_visit_rows'], 'visit row')}, "
        f"{report['n_visit_rows_matched']} matched, {report['n_visit_rows_unmatched']} unmatched "
        f"({report['n_visit_rows_without_folder']} with no folder on disk, "
        f"{report['n_visit_rows_without_serial']} with no usable serial, "
        f"{report['n_visit_rows_without_date']} with no usable date); "
        f"{report['n_participants_with_deployment']} of {report['n_participants']} participants "
        f"have a matched session\n"
        f"  codes on disk    : {report['n_codes_on_disk']}, of which "
        f"{len(report['codes_absent_from_participants'])} absent from the participants file\n"
        f"  header checks    : {report['n_code_mismatches']} file(s) whose enrollment code differs "
        f"from its folder's, {report['n_serial_mismatches']} whose recorded serial differs"
    )


def _given(value: float | None) -> str:
    """A value flag as the run's header shows it; ``--status`` may leave it out."""
    return "not given" if value is None else f"{value:g}"


def run(args: argparse.Namespace) -> int:
    """Entry point. Returns a process exit code."""
    root = Path(args.data_root)
    missing = _entry.refuse_missing_folder(root)
    if missing is not None:
        return missing
    if (args.gap_hours is not None and args.gap_hours <= 0) or (
            args.join_tolerance_days is not None and args.join_tolerance_days < 0):
        print("error: --gap-hours must be above 0 and --join-tolerance-days 0 or more", file=sys.stderr)
        return 2

    # --status alone may leave the two out: the index is then compared with neither.
    print(f"dataset folder        : {root}\n--gap-hours           : {_given(args.gap_hours)}\n"
          f"--join-tolerance-days : {_given(args.join_tolerance_days)}")

    # The input gate before the decode: a root the join cannot use costs
    # seconds to refuse here and tens of minutes to discover after the scan.
    # The index itself is what this script builds, so its state is only a warning.
    compliance = get_root_check("eplus")(root, source_needed=False)
    print(compliance.format())
    if not compliance.ok and not args.status:
        return 1

    try:
        inv = materialize.inventory(root)
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    print_inventory(inv)

    # Every parameter the manifest records is compared: the cut, the join, the
    # file count and the participants file's bytes. The gate passing is what
    # makes the participants file hashable; a --status query over a failing
    # root compares the rest.
    status, reason = materialize.status(
        root,
        gap_hours=args.gap_hours,
        join_tolerance_days=args.join_tolerance_days,
        inv=inv,
        check_participants=compliance.ok,
    )
    print(f"  index            : {status.value} -- {reason}")

    if args.status:
        manifest = materialize.read_manifest(root)
        if manifest is not None:
            print(
                f"  manifest         : {plural(manifest.get('n_files'), 'file')}, "
                f"{plural(manifest.get('n_segments'), 'segment')}, "
                f"{plural(manifest.get('n_deployments'), 'session')}, "
                f"built {manifest.get('built_at')} at git {manifest.get('git_sha')}"
                f"{' (dirty)' if manifest.get('git_dirty') else ''}"
            )
        return 0

    if args.dry_run:
        # Before the OVERWRITE guard: a dry run answers "what would happen" and
        # must never be stopped by the state it is asking about.
        print("  --dry-run: nothing decoded, nothing written.")
        return 0

    # From here the run changes the store, so it holds the dataset's run marker:
    # a second run on this dataset is refused until this one ends
    # (io/run_marker; exit code 4).
    with run_marker.hold(root, command=_entry.command_line('eplus_materialize'), filesystem=None):
        # The OVERWRITE guard, checked before any work starts.
        if args.overwrite:
            if materialize.clear(root):
                print("  --overwrite: cleared cache/")
        elif status is materialize.Status.CURRENT:
            # Nothing to do, said as every builder says it: exit 3, never 0, so a launcher can tell
            # "built now" from "already built".
            print("  Nothing to do: the index is current. Pass --overwrite to build it again.")
            return _entry.EXIT_ALREADY_COMPLETE
        elif status is materialize.Status.STALE:
            # One line, as every refusal: a stale index already holds every part, so a build over it would open no
            # file and change nothing; only clearing it rebuilds.
            print(f"\nREFUSED: the segment index is stale ({reason}), and building over it would change nothing: "
                  "run again with --overwrite, which deletes cache/ and builds it anew.", file=sys.stderr)
            return 1

        try:
            # A decode worker that dies (most often the computer out of memory) breaks the pool; it is said
            # as running out of memory (exit 6), as a store build's is (batch_run.WorkerDied).
            with batch_run._worker_died_on_broken_pool():  # noqa: SLF001 -- the one definition of that answer
                summary = materialize.materialize(
                    root,
                    gap_hours=args.gap_hours,
                    join_tolerance_days=args.join_tolerance_days,
                    workers=args.workers,
                    inv=inv,
                )
        except (FileNotFoundError, schema.SchemaError, ValueError) as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 1

        print_summary(summary)
        print(f"  Wrote {root / materialize.CACHE_DIR}/")
        return 0

#: What ``--help`` ends with: usage examples, printed line for line (``_entry.ExamplesHelpFormatter``).


def build_parser(*, status: bool = False) -> argparse.ArgumentParser:
    """The runner's command line, one definition: the dashboard composes from it too.

    ``status`` builds it for ``--status``, which builds nothing and so needs neither value flag: given, the index
    is compared with them too.
    """
    parser = argparse.ArgumentParser(
        description=_entry.help_description(__doc__, "eplus_materialize"), formatter_class=_entry.CommandHelpFormatter
    )
    parser.add_argument(
        "--data-root", required=True, type=_entry.dataset_root, metavar="FOLDER",
        help="The dataset folder, with the EmbracePlus files under sourcedata/ and the participants file.",
    )
    parser.add_argument(
        "--gap-hours",
        type=float,
        required=not status,
        metavar="H",
        help="A gap wider than H hours between consecutive files of one code and band starts a new session. "
        "Required, above 0: it decides how many sessions there are, "
        "so it is your study's choice; recorded in cache/_MANIFEST. --status does without it.",
    )
    parser.add_argument(
        "--join-tolerance-days",
        type=float,
        required=not status,
        metavar="D",
        help="A visit of the participants file further than D days from the days a session covers is not "
        "matched to it. Required, 0 or more: it decides whose each session is, so it is your study's choice; "
        "recorded in cache/_MANIFEST. --status does without it.",
    )
    parser.add_argument(
        "--workers",
        # The store builds' rule (a whole number above 0; on Windows no more than a process pool takes), so 0 is
        # refused rather than read as "not given".
        type=_entry._build_workers,  # noqa: SLF001 -- the one definition of that rule
        default=None,
        metavar="N",
        help="Processes that open the files at once, one code each, a whole number above 0; by default one for "
        "each processor core Python may use. 1 opens them in the command's own process.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Delete cache/ and build the index again, opening every file. Without it a current index is left "
        "as it is (exit 3) and a stale one stops the run (exit 1).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Check the folder, list the files with their size and say what state the index is in, then stop: "
        "no file is opened and nothing is written.",
    )
    parser.add_argument(
        "--status",
        action="store_true",
        help="Say what state the index is in and what its manifest records, then stop. Unlike the other runs, "
        "it does not stop at a folder that fails its check, and it needs no fastavro, no --gap-hours and no "
        "--join-tolerance-days (given, the index is compared with them too).",
    )
    return parser


def get_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse command-line arguments.

    A run that would open a file needs fastavro (the ``eplus`` extra): without it
    the run is refused here, as bad arguments (exit 2), before the folder is
    checked or anything cleared, as a missing NeuroKit2 is
    (``_entry.refuse_unbuildable``). ``--status`` opens no file, builds nothing
    and so is parsed without the two value flags.
    """
    # Read by a parser of its own, so an abbreviation argparse accepts counts too.
    probe = argparse.ArgumentParser(add_help=False)
    probe.add_argument("--status", action="store_true")
    parser = build_parser(status=probe.parse_known_args(argv)[0].status)
    args = parser.parse_args(argv)
    if not args.status and (why := materialize.reader_missing()) is not None:
        parser.error(why)
    return args


def build(data_root: str | os.PathLike[str], **options: t.Any) -> dict[str, t.Any]:
    """Index a folder of Empatica EmbracePlus recordings, from Python.

    This is the command ``python -m riseup.run.eplus_materialize`` run from
    Python, for a notebook or a script that should not have to open a
    terminal. It is the first of the two steps that process an EmbracePlus
    study, and it is run once, before ``riseup.run.eplus.build``.

    The step exists because of how the device stores its data: as many
    short files, in folders by date, and within a date by code and device.
    The *code* is the enrollment code the study gave out, for a participant
    or for a visit: a folder's name holds it with the device's serial
    number, and the participants file holds it in its ``session_id``
    column. Nothing in that layout says which files make up one recording
    of one participant.

    This function reads every file once and writes what it found as a
    *segment index*, a few small files in the dataset folder's ``cache/``
    directory. The index says which signals each file holds, from when, and
    at what sampling rate. It groups the files that share a code and a
    device into *sessions*: a session is a stretch of recording in which no
    two consecutive files are further apart than ``gap_hours``. And it matches each
    session to a row of the participants file, which lists one visit per
    row: among the rows with the session's code and device, the one nearest
    in date, when it is within ``join_tolerance_days``. A session that the
    rows of two participants fit equally well is matched to neither. The
    recorded values themselves are not copied. ``riseup.run.eplus.build``
    then reads the index to know which files to process for whom.

    In a terminal, a command says how it ended with an *exit code*, a small
    number that is 0 when all went well. From Python, the summary holds
    that number when the run finished (0, or 3 when the index was already
    up to date), and a run that did not finish raises
    ``riseup.run.CommandError``, which holds it too.

    The command and this function check the same things and write the same
    files, and everything the command prints is printed as it runs. One
    default differs: the command reads the files in one process per
    processor core, and this function in one process unless ``workers``
    says otherwise.

    Parameters
    ----------
    data_root : str or pathlib.Path
        The dataset folder: the one that holds ``dataset_description.json``,
        the participants file, and the EmbracePlus files under
        ``sourcedata/``. It is the command's ``--data-root``.
    **options
        The command's options, as keyword arguments. Each has the name it
        has on the command line, without the leading dashes and with the
        other dashes as underscores, and the command's default, except for
        ``workers``: ``--gap-hours 6`` is ``gap_hours=6``, and
        ``--overwrite`` is ``overwrite=True``. The command has six options,
        all described below.

    Other Parameters
    ----------------
    gap_hours : float
        Required, except by a ``status`` call. The longest gap, in hours,
        between two consecutive files of one code and device that are still
        counted as one session; a longer gap starts a new session. It has no
        default because it decides how many sessions a study has: choose it
        from how the devices were worn in your study. It must be above 0.
    join_tolerance_days : float
        Required, except by a ``status`` call. The furthest, in days, that a
        visit's date in the participants file may lie from a session for
        the session to be matched to that visit. It has no default because
        it decides whose recording each session is. It must be 0 or more.
    workers : int, default 1
        How many processes read the files, one code each: a whole number
        above 0. By default the files are read in the calling process
        itself, one code after another. More processes read faster; in a
        script, see Notes. (The command's own default is one process for
        each processor core that Python may use.)
    overwrite : bool, default False
        ``True`` deletes ``cache/`` and builds the index again. By default,
        an index that is up to date is left as it is (exit code 3), and
        one that is out of date stops the run. An index is out of date (the command says
        *stale*) when it was built with other values of ``gap_hours`` or
        ``join_tolerance_days``, from a different number of files, with a
        different participants file, or by a version of RISE UP that laid
        the index out differently.
    dry_run : bool, default False
        ``True`` checks the folder, lists its files, says how much there is
        to read and what state the index is in, and stops: nothing is read
        from the recordings and nothing is written. By default the index is
        built.
    status : bool, default False
        ``True`` says what state the index is in and what it records about
        how it was built, and stops without building. Unlike the other
        calls, it also answers for a folder that fails the check, and it
        needs neither ``gap_hours`` nor ``join_tolerance_days``: given, the
        index is compared with them too. By default the index is built.

    Returns
    -------
    dict
        A summary of the run, with these keys:

        - ``exit_code``: 0 when the index was built, or when a ``dry_run``
          or ``status`` call finished; 3 when the index was already up to
          date and was left as it is (``overwrite=True`` builds it again);
        - ``command``: the same run as a command line, to keep with your
          results or to run in a terminal;
        - ``runner`` (``"eplus_materialize"``), ``finished_utc`` (when the
          run ended, in UTC, as text) and ``peak_rss_bytes`` (the most
          memory your Python process has held since it started, in bytes,
          with the worker processes not counted; ``None`` where the system
          cannot say).

    Raises
    ------
    TypeError
        If an option is not one of the command's (the message lists those
        it has), or its value is of the wrong kind: neither ``True`` nor
        ``False`` for an on/off option, or a collection where one value is
        expected.
    riseup.run.CommandError
        If the run does not finish. Its ``exit_code`` says how:

        - 1: the run was refused. The folder does not fit the layout (the
          report printed first says what is missing); the participants
          file does not conform; or the index is out of date and
          ``overwrite`` was not given.
        - 2: the options were refused. ``gap_hours`` or
          ``join_tolerance_days`` was left out or is out of range, or
          ``workers`` is not a whole number above 0;
          ``data_root`` is not a folder; the ``eplus`` extra, which reads
          the files, is not installed (only a ``status`` call does without
          it), refused before anything is read or deleted; or a script
          asks for several ``workers`` outside
          ``if __name__ == "__main__":`` (see Notes).
        - 4: another run is writing the folder.
        - 6: the computer ran out of memory, or a worker process ended
          without finishing, which most often has the same cause. What was
          already read is kept, and the same call resumes.

        The error's message quotes the lines the command printed last,
        which say why (in the last case under 2 nothing ran, and the
        message says what to change). An error the command did not expect
        is raised as itself, not as a ``CommandError``:
        ``KeyboardInterrupt``, for one, when you interrupt the run.

    See Also
    --------
    - ``riseup.run.eplus.build``: the second step, which reads the index
      and writes the canonical tables.
    - ``riseup.run.CommandError``: the error a run that does not finish
      raises, and what it carries.

    Notes
    -----
    With ``workers`` above 1, each worker process starts by running your
    script again (on macOS and Windows, and on Linux from Python 3.14), so
    a script must make the call under ``if __name__ == "__main__":``; a
    call outside it is refused before anything runs. ``workers`` is 1
    unless you set it, so a plain call needs no such care, and neither does
    a notebook.

    A run that was stopped part of the way continues when the same call is
    made again, and does not read again what it had finished reading.

    Reading the files needs the ``eplus`` extra
    (``pip install "riseup[eplus]"``); without it, every call but a
    ``status`` one is refused at once, with exit code 2.

    Examples
    --------
    On a study's folder the call is
    ``eplus_materialize.build("my-study", gap_hours=6, join_tolerance_days=7)``,
    with the study's own two values (those shown here only stand in for
    them). The demo datasets hold no EmbracePlus recordings, so the index
    cannot be built here from start to finish. What can be shown is the
    first thing the run does, which is to check the folder. The example
    uses the demo dataset of Empatica E4 recordings. Make it first, in a
    terminal:

    ```bash
    python -m riseup.run.demo --data-root riseup-demo-sessions --kind sessions --participants 4
    ```

    Asked to index it as a folder of EmbracePlus recordings, the command
    repeats its settings, lists what such a folder must hold, marks each
    requirement as met (``ok``) or not (``FAIL``), and refuses: there are
    no EmbracePlus files, and the participants file lacks two columns the
    matching needs. The line marked ``WARN`` is no failure: it says that
    the index is not built yet, which is what this call is for. Nothing is
    written. The call raises ``riseup.run.CommandError``, caught here to
    read its exit code.

    >>> from riseup.run import CommandError, eplus_materialize
    >>> try:
    ...     eplus_materialize.build("riseup-demo-sessions", gap_hours=6, join_tolerance_days=7)
    ... except CommandError as error:
    ...     print("exit code:", error.exit_code)
    dataset folder        : riseup-demo-sessions
    --gap-hours           : 6
    --join-tolerance-days : 7
    Checking riseup-demo-sessions against the Empatica EmbracePlus adapter: FAILS (2 problem(s))
      [ok  ] dataset_description.json: declares Acronym "demo_sessions", TabularFileFormat "parquet" and DeploymentRegime "episodic".
      [FAIL] recordings: no Avro file on Empatica's export layout: expected sourcedata/<site>/<study>/participant_data/<date>/<code>-<serial>/raw_data/v*/.
      [ok  ] participants file: 4 row(s), conformant.
      [FAIL] participants columns: this adapter needs participant_id, session_id, device_sn, timestamp; missing:
               - device_sn
               - timestamp
      [WARN] segment index: absent: not built. Build it with python -m riseup.run.eplus_materialize --data-root <folder> --gap-hours <hours> --join-tolerance-days <days> before processing.
    exit code: 1
    """
    # One process from Python unless asked for more, so a plain call from a script runs: the command's own default
    # (a process per core) would make every worker run the calling script again (``_entry.call``).
    options = {"workers": 1, **options}
    return _entry.call('eplus_materialize', run, get_args, build_parser, {"data_root": data_root, **options})


def main(argv: list[str] | None = None) -> int:
    """Console entry point: parse ``argv`` and run. Returns the exit code.

    A stop (SIGTERM) unwinds cleanly, and a dataset another run is writing is
    refused with exit code 4 (``riseup.run._entry``).
    """
    return _entry.run_main('eplus_materialize', run, get_args, argv)


if __name__ == "__main__":
    raise SystemExit(main())
