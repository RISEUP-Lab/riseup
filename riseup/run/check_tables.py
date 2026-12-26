"""Check that a dataset folder's tables are finished and meet the standard.

For tables you saved yourself, and for any dataset folder. Checks each
canonical table there is (epochs, coverage, intervals, daily), the sessions
table, the participants file and its description, and the covariates, label
files and splits. It only reads: nothing in the folder changes.

One line is printed for each check: [ok  ] passed; [WARN] for something
missing or unusable that only some later steps need; [FAIL] for a problem that
stops later steps, with the reason. The command exits with 1 if anything
failed.

Of a table saved as several files, three are read, spread across it; --shards
changes how many.

examples:
  # Check a folder.
  python -m riseup.run.check_tables --data-root my-study

  # Read every file of every table.
  python -m riseup.run.check_tables --data-root my-study --shards 0
"""

# For developers (the docstring above is the command's --help description, shown as written):
#
# Check the canonical tables of a dataset folder: are they finished, and do they meet the standard?
#
# For a study that brings its own tables, and for any dataset folder. The check
# reads the folder's build record (``wearables/_BUILD.json``) when it has one: a
# build that did not finish fails, since its tables may be an earlier build's.
# Then it checks each canonical table (``epochs`` at each epoch length,
# ``coverage``, ``intervals``, ``daily``) with the rules RISE UP's own commands
# apply to the tables they write, and that the rows of ``epochs`` and
# ``coverage`` hold the epoch length their file is named for; then the
# participants file and its column dictionary (``participants.json``), and, when
# the folder holds them, the ``sessions`` table, the covariates file, the label
# files under ``labels/`` and the splits under ``splits/``.
#
# It prints one line per check: ``[ok  ]``, ``[WARN]`` for something only some
# later steps need, or ``[FAIL]`` for a problem that stops later steps. For each
# table it names the first rule the table breaks. A table that cannot be read
# as its column types (text in a column of numbers, a time with a time zone, an
# empty cell in ``is_valid_day``) is a ``[FAIL]`` line with the reason.
#
# A table saved as several shards is sampled: three shards spread across it by
# default (``--shards``; ``0`` reads every shard). The read is priced first and
# refused above the byte budget unless ``--force-full-read``. It only reads:
# nothing in the dataset folder is changed.
#
# Exit codes: 0 nothing failed (warnings do not count); 1 a check failed; 2 bad
# options, a folder that does not exist, a read over the byte budget, or
# ``--unit-lengths`` with nothing to count on; 6 out of memory (read fewer shards with ``--shards``); 130
# interrupted with Ctrl-C; 143 stopped. After 130 or 143, run it again.

# For the developer. The route is "bring your own canonical tables": a dataset with no RISE UP adapter reaches every
# downstream tool by supplying the three computed tables and a participants file, and this runs the same gates every
# adapter's output passes (`schema.assert_canonical_*`, through `canonical.read_canonical_tables(validate=True)`)
# over the tables as they stand. The participants file's check is `tables/participants.validate_participants_file`,
# its dictionary's `tables/participants.check_dictionary`; the sessions table's `tables/sessions.check_sessions`
# (every session of the coverage table listed, each row naming exactly one participants row); the covariates'
# `tables/covariates`; a label file is read as a task reads it (one built from participants columns held to them,
# `outcomes.labels.participants_fingerprint`), a split as a run reads it. A cohort-scale table is read shard by
# shard and priced first (`io/budget`), as every cohort-scale read in this package is; a single file is one shard.
# Read-only: it holds no run marker. A read that fails (`schema.SchemaError` from the strict text reader, or any
# reader error) is a FAIL line, never a traceback.

from __future__ import annotations

import argparse
import sys

from riseup.preprocessing import schema
from riseup.preprocessing.datasets.compliance import FAIL
from riseup.preprocessing.datasets.compliance import PASS
from riseup.preprocessing.datasets.compliance import WARN
from riseup.preprocessing.datasets.compliance import Check
from riseup.preprocessing.datasets.compliance import ComplianceReport
from riseup.preprocessing.io import budget
from riseup.preprocessing.io import canonical
from riseup.preprocessing.io import paths
from riseup.preprocessing.io import processes
from riseup.preprocessing.io import run_marker
from riseup.preprocessing.tables import covariates as covariates_table
from riseup.preprocessing.tables import participants as participants_table
from riseup.run import _entry

#: Shards read by default, spread across each table.
DEFAULT_SHARDS: int = 3


def _count(n: int, word: str, many: str | None = None) -> str:
    """``n`` and ``word``, plural unless ``n`` is 1, as the report says counts (``1 column``, ``2 categories``)."""
    return f"{n:,} {word if n == 1 else (many or word + 's')}"


def _command(runner: str, argv: list[str]) -> str:
    """``python -m riseup.run.<runner> argv`` as the report names a command: as the documentation spells it,
    ``python``, never this machine's interpreter path, which a report pasted elsewhere should not carry
    (``processes.runner_command`` names that path, for a command the dashboard shows to copy on this machine)."""
    return processes.join_for_shell(["python", "-m", f"riseup.run.{runner}", *argv])


def _coverage_command(root: paths.StorePath) -> str:
    """The command that derives a missing coverage table (``canonical.derive_coverage_argv``)."""
    return _command(canonical.COVERAGE_RUNNER, canonical.derive_coverage_argv(root))


def _tables(root, filesystem) -> list[tuple[str, int | None]]:
    """Every ``(table, epoch_length_s)`` the dataset folder should hold."""
    lengths = canonical.available_epoch_lengths(root, filesystem=filesystem)
    return [
        (table, length if table in canonical.PER_RESOLUTION_TABLES else None)
        for table in canonical.CANONICAL_TABLES
        for length in (lengths if table in canonical.PER_RESOLUTION_TABLES else [None])
    ]


def check_store(
    root: paths.StorePath,
    *,
    filesystem=None,
    shards: int = DEFAULT_SHARDS,
    force_full_read: bool = False,
    byte_budget: int | None = None,
) -> tuple[ComplianceReport | None, str | None]:
    """Check the dataset folder at ``root``; the runner and the dashboard both call this.

    Returns
    -------
    report : ComplianceReport or None
        ``None`` when the read was refused.
    refusal : str or None
        Why the read was refused (over the byte budget), or ``None``.
    """
    if shards < 0:
        raise ValueError(f"shards must be 0 (every shard) or more, got {shards}")
    checks: list[Check] = []
    build = check_build_record(root, filesystem=filesystem)
    if build is not None:
        checks.append(build)

    try:
        tables = _tables(root, filesystem)
    except (FileNotFoundError, ValueError) as exc:
        tables = []
        checks.append(Check("dataset folder", FAIL, _entry.description_refusal(root, filesystem) or str(exc)))
    if not any(t == "epochs" for t, _ in tables):
        checks.append(Check("epochs", FAIL, "There is no epochs table: nothing downstream can "
                            "read this dataset without one."))

    readable: list[tuple[str, int | None]] = []
    for table, length in tables:
        label = table if length is None else f"{table} at {length} s"
        state = canonical.canonical_table_state(root, table, epoch_length_s=length,
                                                filesystem=filesystem)
        if state == canonical.STATE_COMPLETE:
            readable.append((table, length))
        elif state == canonical.STATE_ABSENT and table in canonical.DERIVED_TABLES:
            checks.append(Check(label, WARN,
                                "Not present: the tables were written outside RISE UP's writers. "
                                "It is derived from the epochs, without recomputing anything: "
                                + _coverage_command(root)))
        elif state == canonical.STATE_ABSENT:
            checks.append(Check(label, WARN if table != "epochs" else FAIL,
                                "Not present." + (" Optional: sleep and day-level views need it."
                                                  if table != "epochs" else "")))
        else:
            checks.append(Check(label, FAIL, f"The table is {state}: it was never marked "
                                "finished, or a rebuild is in progress."))

    if readable:
        finest = min(length for t, length in readable if t == "epochs") if any(
            t == "epochs" for t, _ in readable) else None
        cohort = canonical.cohort_participants(
            root, readable[0][0], epoch_length_s=finest if readable[0][0] == "epochs" else None,
            filesystem=filesystem,
        )
        all_shards = sorted(int(i) for i in cohort["shard_idx"].unique())
        chosen = all_shards if shards == 0 else budget.select_shards(all_shards, shards)
        estimated = budget.estimate_read_bytes(root, n_selected=len(chosen),
                                               n_total=len(all_shards), filesystem=filesystem)
        refused = budget.refusal(estimated, force=force_full_read, budget=byte_budget,
                                 hint="Read fewer shards with --shards N.", root=root)
        if refused:
            return None, refused
        print(f"reading {len(chosen)} of {len(all_shards)} shard(s)"
              + (f" (~{budget.human(estimated)})" if estimated else ""))

        for table, length in readable:
            label = table if length is None else f"{table} at {length} s"
            problems: list[str] = []
            n_rows = 0
            # A table in one file has no shards to name: its lines say what is wrong, with no "shard 0:".
            single = paths.exists(canonical.canonical_path(root, table, epoch_length_s=length, filesystem=filesystem),
                                  filesystem)
            for shard in chosen:
                ids = list(cohort.loc[cohort["shard_idx"] == shard, "participant_id"])
                # The read is the check: validate=True runs the table's gate, and a value the reader cannot cast
                # (a text table read strictly, a parquet column of another type) is refused with its reason. Either
                # is this table's FAIL line, never a traceback.
                try:
                    frame = canonical.read_canonical_tables(
                        root, tables=[table], epoch_length_s=length, participant_ids=ids,
                        require_complete=True, validate=True, filesystem=filesystem, progress=False,
                    )[table]
                except (ValueError, TypeError) as exc:  # schema.SchemaError is a ValueError
                    problem = str(exc) if single else f"shard {shard}: {exc}"
                    if problem not in problems:
                        problems.append(problem)
                    continue
                n_rows += len(frame)
            checks.append(
                Check(label, FAIL, "Does not conform to the canonical schema.", tuple(problems))
                if problems else
                Check(label, PASS, f"Meets the standard ({n_rows:,} rows read"
                      + ("" if len(chosen) == len(all_shards) else
                         f", from {len(chosen)} of its {_count(len(all_shards), 'part')}") + ").")
            )

    # The participants file's own gate, once: the checks that read it beside another table run only on a file
    # that passes, and say so otherwise, so a file failing its gate is one warning rather than a traceback.
    problems = participants_table.validate_participants_file(root, filesystem=filesystem)
    participants_conform = not problems
    checks.append(
        Check("participants file", WARN, "Not usable as it stands; exploring still works, "
              "grouping and labels do not.", tuple(problems))
        if problems else Check("participants file", PASS, "Present and meets the standard.")
    )
    dictionary = check_participants_dictionary(root, filesystem=filesystem, participants_conform=participants_conform)
    if dictionary is not None:
        checks.append(dictionary)
    tokens = participants_table.validate_text_file_tokens(
        root, filesystem=filesystem)
    if tokens:
        checks.append(Check("participants file, undescribed columns", WARN, "Holds a token another tool writes for "
                            "a missing value in a column of numbers, read here as text.", tuple(tokens)))
    sessions = check_sessions_table(root, filesystem=filesystem, force_full_read=force_full_read,
                                    byte_budget=byte_budget, participants_conform=participants_conform)
    if sessions is not None:
        checks.append(sessions)
    covariates = check_covariates_file(root, filesystem=filesystem,
                                       force_full_read=force_full_read, byte_budget=byte_budget)
    if covariates is not None:
        checks.append(covariates)
    checks += check_label_files(root, filesystem=filesystem, force_full_read=force_full_read,
                                byte_budget=byte_budget, participants_conform=participants_conform)
    checks += check_split_files(root, filesystem=filesystem, byte_budget=byte_budget, force_full_read=force_full_read)
    return ComplianceReport("canonical tables", str(root), tuple(checks), adapter=False), None


def check_build_record(root: paths.StorePath, *, filesystem=None) -> Check | None:
    """Whether the store's last build finished, from its build record; ``None`` when it has none.

    The table states (``canonical.canonical_table_state``) say whether each
    table is finished, not whether the build that wrote it did: a rebuild that
    stops before marking a table can leave an earlier build's table reading as
    complete. The build record says, read beside the dataset's run marker by
    ``canonical.last_build``, the one reading the dashboard's Dataset and
    Preprocess tabs share. A record that is not complete is a ``FAIL``: with no
    live run on the dataset (``io/run_marker``; a marker whose process is dead
    does not count), the build stopped, and the next step is to rerun it (it
    resumes, or ``canonical.close_written_build`` closes its record); with
    one (the build itself, or another run the dataset's marker names), the
    report says a run is writing the dataset now and to check again when it
    ends. A finished build passes, naming when it finished. A store with no
    record (built before records existed, or brought) is *unknown*, never out
    of date, so it gets no line, as before records existed.
    """
    last = canonical.last_build(root, filesystem=filesystem)
    if last.state == canonical.BUILD_UNRECORDED:
        return None
    record = last.record or {}
    if last.state == canonical.BUILD_FINISHED:
        return Check("last build", PASS, f"Finished {record.get('finished_utc') or 'at an unrecorded time'} "
                     f"(build {str(record.get('build_id'))[:12]}).")
    started = f"started {record.get('started_utc') or 'at an unrecorded time'}: {record.get('command') or '?'}"
    if last.state == canonical.BUILD_RUNNING:
        now = ("and a run is writing this dataset now: check again when it ends."
               if last.marker_state == run_marker.LIVE else
               "and a run on another machine may be writing this dataset: check again when it ends, or clear its "
               "marker if it has stopped.")
        running = str(run_marker.RunInProgress(last.marker, last.marker_state, run_marker.marker_path(root)))
        return Check("last build", FAIL, f"The last build of this dataset folder has not finished, {now}",
                     (running, f"the build {started}"))
    return Check("last build", FAIL, "The last build of this dataset folder did not finish; its tables may be from an "
                 "earlier build. Rerun the build without --overwrite: it resumes where it stopped, records the build "
                 "as finished where it had written every table, or says why it cannot.",
                 (f"the build {started}",))


def check_participants_dictionary(
    root: paths.StorePath, *, filesystem=None, participants_conform: bool,
) -> Check | None:
    """The participants column dictionary's check, or ``None`` when the root supplies none.

    ``participants.json`` is optional, so absence is not reported (every column
    is then read by its file type). Present, it is checked against the
    participants file (``tables/participants.check_dictionary``);
    a problem is a ``WARN``, as for the participants file: only a consumer
    reading that column (a label file built from it, a split balanced on it)
    refuses, and it names the same problem. Counts are exact.

    ``participants_conform`` is the participants file's own gate, run once by
    :func:`check_store`: against a file that does not pass it, only the
    dictionary's own shape is checked (``tables/participants.entry_problems``),
    and the check says its columns were not.
    """
    name = participants_table.DICTIONARY_FILENAME
    if not participants_conform:
        try:
            dictionary = participants_table.read_dictionary(root, filesystem=filesystem)
        except ValueError as exc:
            return Check(name, WARN, "Not usable as it stands.", (str(exc),))
        if dictionary is None:
            return None
        shape = tuple(p for column, entry in dictionary.items()
                      for p in participants_table.entry_problems(str(column), entry))
        return Check(name, WARN, "Not checked against the participants file, which does not conform (above); "
                     "its entries are checked on their own.", shape)
    problems = participants_table.validate_participants_dictionary(
        root, filesystem=filesystem)
    if problems is None:
        return None
    if problems:
        return Check(name, WARN, "Does not agree with the participants file: a column failing its entry is refused "
                     "by any command reading it until it is fixed, and an entry naming no column of the file is "
                     "read by nothing.", tuple(problems))
    dictionary = participants_table.read_dictionary(root, filesystem=filesystem) or {}
    levelled = sum(1 for entry in dictionary.values() if participants_table.has_levels(entry))
    return Check(name, PASS, f"Present and meets the standard ({_count(len(dictionary), 'column')} described, "
                 f"{levelled} with Levels).")


def check_sessions_table(
    root: paths.StorePath,
    *,
    filesystem=None,
    force_full_read: bool = False,
    byte_budget: int | None = None,
    participants_conform: bool,
) -> Check | None:
    """The store's sessions table's check, or ``None`` when the store holds none.

    Optional, so absence is not reported: the participants file's ``session_id``
    then names the store's sessions. Present, it is read (priced), gated, and
    held to the store's sessions (``tables/sessions.read_store_sessions``, every
    resolution's coverage table) and to the participants file
    (``tables/sessions.check_against_store`` and ``check_against_participants``).
    A table that is unfinished, fails its gate or does not list the store's
    sessions is a ``FAIL``, as for any canonical table; one whose rows no longer
    name the participants file's rows is a ``WARN``, as for the participants
    file (only the label command reads it, and it refuses with the same words).
    A store whose coverage tables are not all complete is a ``WARN``, "not
    checked", carrying the reader's refusal (each coverage table's own state is
    reported above it), and the report goes on. Against a participants file
    that does not pass its own gate (``participants_conform``, run once by
    :func:`check_store`) it is not checked, and says so. A store whose tables
    cannot be located (no ``dataset_description.json``, or no declared
    ``TabularFileFormat``) is a ``FAIL`` carrying the reason, as the dataset
    folder's own check reports it, and the report goes on.
    """
    from riseup.preprocessing.tables import sessions as sessions_table

    name = "sessions"
    try:
        state = sessions_table.sessions_state(root, filesystem=filesystem)
    except (FileNotFoundError, ValueError) as exc:
        return Check(name, FAIL, "Not checked: the dataset folder's tables cannot be located.",
                     (_entry.description_refusal(root, filesystem) or str(exc),))
    if state == canonical.STATE_ABSENT:
        return None
    if state != canonical.STATE_COMPLETE:
        return Check(name, FAIL, f"The table is {state}: it was never marked finished, or a rebuild is in progress.")
    try:
        frame = sessions_table.read_sessions(root, filesystem=filesystem, byte_budget=byte_budget,
                                             force_full_read=force_full_read)
        store = sessions_table.read_store_sessions(root, filesystem=filesystem, byte_budget=byte_budget,
                                                   force_full_read=force_full_read)
    except sessions_table.CoverageNotComplete as exc:
        return Check(name, WARN, "Not checked: the sessions of the canonical tables are read only from a dataset "
                     "folder whose every coverage table is complete.", (str(exc),))
    except (ValueError, schema.SchemaError) as exc:
        return Check(name, FAIL, "Not usable as it stands.", (str(exc),))
    own = sessions_table.check_against_store(frame, coverage=store)
    if own:
        return Check(name, FAIL, "Does not describe the sessions of the canonical tables.", tuple(own))
    if not participants_conform:
        return Check(name, WARN, "Agrees with the canonical tables; not checked against the participants file, "
                     "which does not conform (see above).")
    try:
        people = participants_table.read_participants(root, filesystem=filesystem)
    except (FileNotFoundError, ValueError):
        return Check(name, WARN, "Agrees with the canonical tables; not checked against the participants file, "
                     "which cannot be read (see above).")
    against = sessions_table.check_against_participants(frame, participants=people)
    if against:
        return Check(name, WARN, "Agrees with the canonical tables, not with the participants file: the label "
                     "command refuses it until the tables are rebuilt against this file.", tuple(against))
    return Check(name, PASS, f"Present and meets the standard ({_count(len(frame), 'session')}, each listed in "
                 "the coverage table and naming one participants row).")


def check_covariates_file(
    root: paths.StorePath,
    *,
    filesystem=None,
    force_full_read: bool = False,
    byte_budget: int | None = None,
) -> Check | None:
    """The supplied covariates table's check, or ``None`` when the root supplies none.

    Optional, so absence is not reported. Present, it is read whole (priced, and
    refused over the budget as a ``WARN`` that says so) and gated with its
    dictionary (``tables/covariates.check_covariates``). A failure is a ``WARN``,
    as for the participants file: exploring still works, and only the rungs that
    read covariates need it.

    The table's row count is printed exactly, as every count is.
    """
    try:
        if covariates_table.find_covariates_file(root, filesystem=filesystem) is None:
            return None
        table, dictionary = covariates_table.read_covariates(
            root, filesystem=filesystem, byte_budget=byte_budget, force_full_read=force_full_read)
    except (FileNotFoundError, ValueError) as exc:
        return Check("covariates file", WARN, "Not usable as it stands; the models that read "
                     "covariates cannot run.", (str(exc),))
    problems = covariates_table.check_covariates(table, dictionary)
    if problems:
        return Check("covariates file", WARN, "Not usable as it stands; the models that read "
                     "covariates cannot run.", tuple(problems))
    return Check("covariates file", PASS,
                 f"Present and meets the standard ({len(table):,} rows, "
                 f"{_count(len(dictionary), 'covariate')}).")


def check_label_files(
    root: paths.StorePath,
    *,
    filesystem=None,
    force_full_read: bool = False,
    byte_budget: int | None = None,
    participants_conform: bool,
) -> list[Check]:
    """One check per label file under ``labels/``; none when the root has no labels.

    Each file is read the way a task reads it (``outcomes.labels.read_labelling``):
    priced, gated by ``labeling.assert_label_file``, held to its catalogue entry
    and ``label_source_version``, and every named selection the entry declares is
    resolved. A catalogue entry naming a file that is not there is reported too.
    A failure is a ``WARN``, as for the participants file: exploring still works,
    and only the tasks that read that labelling need it.

    A value file (``labeling.label_file_kind``: ``label_value``, a number per
    session) is read the same way, so the reader's refusals apply to it (a
    selection, or an entry naming state keys); it is reported as a value file,
    with no states.

    A file built from participants columns (its entry's ``built_from`` names a
    ``column``) is also held to the participants file as it stands: the
    fingerprint its entry records (``outcomes.labels.participants_fingerprint``,
    which covers the columns' ``Levels`` keys too, a banded file's bands, and a
    value file's column ``Units``, its ``built_from`` ``kind`` saying which)
    against the current file's. A different one is a ``WARN`` (the columns it was
    built from changed, so the label command may now write a different file); an
    entry written before the fingerprint was recorded, or a participants file
    that does not pass its own gate (``participants_conform``, run once by
    :func:`check_store`), is reported as not checked, never as changed.

    A file's row count is printed exactly, as every count is.
    """
    from riseup.preprocessing.outcomes import labels

    if not paths.exists(paths.join(root, labels.LABELS_DIRNAME), filesystem):
        return []
    unusable = "Not usable as it stands; the tasks that read this labelling cannot run."
    try:
        listing = labels.list_labellings(root, filesystem=filesystem)
        catalogue = labels.read_catalogue(root, filesystem=filesystem)
    except (FileNotFoundError, ValueError) as exc:
        return [Check(f"{labels.LABELS_DIRNAME}/{labels.CATALOGUE_FILENAME}", WARN, unusable, (str(exc),))]

    checks: list[Check] = []
    people: list = []  # the participants file and its dictionary, read once, when a file is checked against them
    for name in listing["name"]:
        label = f"{labels.LABELS_DIRNAME}/{name}.parquet"
        try:
            read = labels.read_labelling(root, name, filesystem=filesystem, byte_budget=byte_budget,
                                         force_full_read=force_full_read)
            selections = sorted(labels.selections_of(read.entry, read.kept_states))
            for selection in selections:
                labels.read_labelling(root, name, selection=selection, filesystem=filesystem,
                                      byte_budget=byte_budget, force_full_read=force_full_read)
        except (FileNotFoundError, ValueError, schema.SchemaError) as exc:
            checks.append(Check(label, WARN, unusable, (str(exc),)))
            continue
        conformant = (f"Present and meets the standard ({len(read.rows):,} rows, "
                      + ("a value file, one number per session" if read.kind == "value" else
                         _count(len(read.kept_states), "category", "categories"))
                      + (f", selections {', '.join(selections)}" if selections else "")
                      + ("" if read.entry is not None else "; no catalogue"))
        built = (read.entry or {}).get("built_from")
        if not isinstance(built, dict) or "column" not in built:
            checks.append(Check(label, PASS, conformant + ")."))
            continue
        recorded = built.get("participants_fingerprint")
        if recorded is None:
            checks.append(Check(label, PASS, conformant + "; not checked against the participants file: its "
                                "catalogue entry records no fingerprint of the columns it was built from)."))
            continue
        if not participants_conform:
            checks.append(Check(label, PASS, conformant + "; not checked against the participants file, which "
                                "does not conform (above))."))
            continue
        columns = [built["column"], *built.get("qualifiers", [])]
        gone: tuple[str, ...] = ()
        try:
            if not people:
                people.append((participants_table.read_participants(root, filesystem=filesystem),
                               participants_table.read_dictionary(root, filesystem=filesystem)))
            current = labels.participants_fingerprint(people[0][0], column=built["column"],
                                                      qualifiers=built.get("qualifiers", []),
                                                      dictionary=people[0][1], kind=built.get("kind", "state"),
                                                      bands=built.get("bands"))
        except (FileNotFoundError, ValueError) as exc:
            current, gone = None, (str(exc),)
        if current == recorded:
            checks.append(Check(label, PASS, conformant + "; built from the participants file as it stands)."))
            continue
        bands = ([labels.format_bands([labels.Band(b["state"], b["low"], b["high"]) for b in built["bands"]])]
                 if built.get("bands") else [])
        command = _command("labels", [
            "--data-root", str(root), "--labelling", name, "--column", built["column"],
            *(["--bands", *bands] if bands else []),
            *[word for q in built.get("qualifiers", []) for word in ("--qualifier", q)],
            "--mode", built.get("mode", "<mode>"),
            *(["--kind", "value"] if built.get("kind") == "value" else [])])
        checks.append(Check(label, WARN, conformant + "), and the participants file has changed in the columns it "
                            "was built from, so the label command may now write a different file.", (
                                *gone, f"built from {', '.join(columns)} and the participants file's key; rebuild "
                                f"it with {command} --dry-run to compare, and --overwrite to replace it")))
    on_disk = {f"{name}.parquet" for name in listing["name"]}
    # A reserved file's entry (an other-events table) is listed apart: labels.list_labellings does not list it.
    catalogued = {f for f in (catalogue or {}).get("files", {})
                  if not f.removesuffix(".parquet").endswith(labels.RESERVED_SUFFIXES)}
    for missing in sorted(catalogued - on_disk):
        checks.append(Check(f"{labels.LABELS_DIRNAME}/{missing}", WARN,
                            f"Listed in {labels.CATALOGUE_FILENAME} but not present."))
    return checks


def check_split_files(
    root: paths.StorePath,
    *,
    filesystem=None,
    byte_budget: int | None = None,
    force_full_read: bool = False,
) -> list[Check]:
    """One check per frozen split under ``splits/``; none when the root has no splits.

    Each ``splits/<name>.parquet`` is read the way a run reads it
    (``outcomes.split_files.read_frozen_split``): its columns, folds and
    task sets checked, and its assignment, folds, task sets and matched
    sets (``<name>_matching.parquet``, when present) held to the freeze record
    (``<name>.frozen.json``, or the legacy ``_FROZEN.json`` naming it). A failure is a ``WARN``: only the runs that read that split
    need it. Each optional table beside a split that is present gets a check of its own, through its own gate: the
    table of its controls' care (``<name>_control_care.parquet``, ``outcomes.control_care.read_control_care``) and
    that of their windows (``<name>_control_windows.parquet``, ``outcomes.control_windows.read_control_windows``).
    """
    from riseup.preprocessing.outcomes import control_care, control_windows, split_files

    directory = paths.join(root, split_files.SPLITS_DIRNAME)
    if not paths.exists(directory, filesystem):
        return []
    files = {entry for entry, is_file in paths.list_dir(directory, filesystem) if is_file}
    names = split_files.list_splits(root, filesystem=filesystem)
    checks: list[Check] = []
    for name in names:
        label = f"{split_files.SPLITS_DIRNAME}/{name}"
        try:
            frozen = split_files.read_frozen_split(root, name, filesystem=filesystem, byte_budget=byte_budget,
                                                   force_full_read=force_full_read)
            has_sets = split_files.matching_file(name) in files
            if has_sets:
                split_files.read_matched_sets(frozen, root, filesystem=filesystem, byte_budget=byte_budget,
                                              force_full_read=force_full_read)
        except (FileNotFoundError, KeyError, ValueError) as exc:
            checks.append(Check(label, WARN, "Not usable as it stands; the runs that read this split "
                                "cannot run.", (str(exc),)))
            continue
        if frozen.subset_assignment_hash is not None and not frozen.subsets_frozen:
            checks.append(Check(label, WARN, "Its task sets are not in its freeze record, so no task reads "
                                "this split until they are frozen (python -m riseup.run.split --data-root <folder> --name <split> "
                                "--add-subsets)."))
            continue
        frozen_parts = ["assignment"] + (["folds"] if frozen.folds_frozen else []) + (
            ["matched sets"] if frozen.matching_frozen else []) + (["task sets"] if frozen.subsets_frozen else [])
        checks.append(Check(label, PASS, f"Present and frozen ({', '.join(frozen_parts)} "
                            "agree with the freeze record)."))
        for file, read, held, needed_by in (
                (split_files.care_file(name), control_care.read_control_care, "characteristics",
                 "the experiments that split the controls by their care (control_groups)"),
                (split_files.windows_file(name), control_windows.read_control_windows, "windows",
                 "the experiments that read the alarms in the controls' windows (control_windows)")):
            if file not in files:
                continue
            label = f"{split_files.SPLITS_DIRNAME}/{file}"
            try:
                table = read(root, frozen, filesystem=filesystem, byte_budget=byte_budget,
                             force_full_read=force_full_read)
            except (FileNotFoundError, KeyError, ValueError) as exc:
                checks.append(Check(label, WARN, f"Not usable as it stands; {needed_by} cannot run.", (str(exc),)))
                continue
            checks.append(Check(label, PASS, "Present, and of this split's matched sets "
                                             f"({', '.join(getattr(table, held))})."))
    return checks


def run(args: argparse.Namespace) -> int:
    if args.shards < 0:
        print(f"--shards must be 0 (every shard) or more, got {args.shards}", file=sys.stderr)
        return 2
    root, filesystem = paths.resolve(args.data_root)
    # A local folder only: a gs:// folder is checked from its listing.
    missing = _entry.refuse_missing_folder(root, filesystem)
    if missing is not None:
        return missing
    report, refused = check_store(root, filesystem=filesystem, shards=args.shards,
                                  force_full_read=args.force_full_read,
                                  byte_budget=budget.budget_from_args(args))
    if refused:
        print(refused, file=sys.stderr)
        return 2
    print(report.format())
    if args.unit_lengths is not None:
        code = print_units_per_length(root, args, filesystem=filesystem)
        if code:
            return code
    return 0 if report.ok else 1


def _lengths(text: str) -> list[int]:
    try:
        lengths = [int(part) for part in text.split(",") if part.strip()]
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"not a comma list of whole days: {text!r}") from error
    if not lengths or any(length < 1 for length in lengths):
        raise argparse.ArgumentTypeError(f"unit lengths are whole days >= 1, got {text!r}")
    return lengths


def print_units_per_length(root, args: argparse.Namespace, *, filesystem=None) -> int:
    """``--unit-lengths``: how many units the coverage table holds at each *L*.

    Per resolution the store holds a complete coverage table at (or the one
    ``--epoch-length-s`` names). Counts are exact.
    Returns an exit code: 0, or 2 for a refused read or an unusable table.
    """
    from riseup.models.tasks import support

    if args.max_gap_days is None:
        print("--unit-lengths needs --max-gap-days: the gap budget decides which units exist", file=sys.stderr)
        return 2
    states = support.coverage_resolutions(root, filesystem=filesystem)
    resolutions = ([args.epoch_length_s] if args.epoch_length_s is not None
                   else sorted(e for e, state in states.items() if state == canonical.STATE_COMPLETE))
    if not resolutions:
        print("\nunits per length: no complete coverage table to place units on: "
              + _coverage_command(root), file=sys.stderr)
        return 2
    print(f"\nunits per length (non-overlapping, max_gap_days={args.max_gap_days}; "
          "units lie on whole calendar days of one session)")
    for epoch_length_s in resolutions:
        try:
            table = support.units_per_length(
                root, args.unit_lengths, epoch_length_s=epoch_length_s, max_gap_days=args.max_gap_days,
                filesystem=filesystem, byte_budget=budget.budget_from_args(args),
                force_full_read=args.force_full_read)
        except ValueError as error:  # NotSupported included
            print(f"  {epoch_length_s:>5} s : {error}", file=sys.stderr)
            return 2
        for row in table.itertuples():
            print(f"  {epoch_length_s:>5} s, L={row.length:<3}: {row.n_units:,} units, "
                  f"{row.n_participants:,} participants, "
                  f"{row.n_sessions:,} sessions"
                  + ("" if row.circadian_applicable else "; circadian features not applicable (L below "
                     "min_valid_days_per_window)"))
    return 0


def build_parser() -> argparse.ArgumentParser:
    """The runner's command line, one definition: the dashboard composes from it too."""
    parser = argparse.ArgumentParser(
        description=_entry.help_description(__doc__, "check_tables"), formatter_class=_entry.CommandHelpFormatter
    )
    parser.add_argument("--data-root", required=True, type=_entry.dataset_root,
                        help="The dataset folder: a local path or a gs:// address.")
    parser.add_argument("--shards", type=int, default=DEFAULT_SHARDS, metavar="N",
                        help="How many shards of each table to read, spread across it (a shard is one of the files a "
                             "large table is saved in); 0 reads every one. A table saved as one file is read whole.")
    lengths = parser.add_argument_group("counting windows (optional)")
    lengths.add_argument("--unit-lengths", type=_lengths, default=None, metavar="L,L",
                         help="Also count the windows the recorded days can hold, side by side, at each of these "
                              "lengths in whole days (1,7,28).")
    lengths.add_argument("--max-gap-days", type=int, default=None, metavar="N",
                         help="The longest run of days with no data that a window may span; required with "
                              "--unit-lengths.")
    lengths.add_argument("--epoch-length-s", type=int, default=None, metavar="S",
                         help="Count windows for the tables of this epoch length only, in seconds (default: every "
                              "epoch length with a complete coverage table).")
    budget.add_budget_arguments(parser)
    return parser


def get_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse ``argv`` into the runner's arguments."""
    return build_parser().parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """Console entry point: parse ``argv`` and run. Returns the exit code."""
    return _entry.run_main("check_tables", run, get_args, argv)


if __name__ == "__main__":
    raise SystemExit(main())
