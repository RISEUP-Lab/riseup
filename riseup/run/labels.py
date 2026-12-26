"""Write a label file: what is known about each participant, for an analysis.

A label is a category, such as a diagnosis, or a number, such as the total of
a questionnaire, and belongs to a recording session or to a dated period. The
command takes the labels from a column of the participants file (--column), or
from a file you wrote (--from-file). It checks them and writes
labels/<name>.parquet, listed in the catalogue labels/_CATALOGUE.json.

A cut-off on a score comes from you: --bands has no default. Start with
--dry-run: it prints every label with its counts, and writes nothing.

examples:
  # The categories of a column, one for each session; writes nothing.
  python -m riseup.run.labels --data-root my-study --labelling condition --column condition --mode session --dry-run

  # A score, as a number.
  python -m riseup.run.labels --data-root my-study --labelling phq9_total --column phq9_total --mode session --kind value

  # A score cut into two categories at your own thresholds.
  python -m riseup.run.labels --data-root my-study --labelling score_bands --column score --mode session --bands "low=:10,high=20:"

  # A label file you wrote yourself.
  python -m riseup.run.labels --data-root my-study --labelling condition --from-file condition.csv
"""

# For developers (the docstring above is the command's --help description, shown as written):
#
# Write one label file, from participants columns or from the study's own file: the generic step to ``labels/``.
#
# A **labelling** (``labels/<name>.parquet``) is what a task reads as its target.
# A study whose participants file already holds the states, per visit or per
# dated span, needs no code of its own to write one::
#
#     python -m riseup.run.labels --data-root data/MINE --labelling condition \
#         --column condition --mode session --dry-run
#     python -m riseup.run.labels --data-root data/MINE --labelling condition_phase \
#         --column condition --qualifier phase --mode session
#     python -m riseup.run.labels --data-root data/MINE --labelling phq9_total \
#         --column phq9_total --mode session --kind value --dry-run
#     python -m riseup.run.labels --data-root data/MINE --labelling score_bands \
#         --column score --bands "low=:10,high=20:" --mode session --dry-run
#
# ``--kind state`` (the default) writes a **state** file, the column's values as
# states (``label_state``); ``--kind value`` a **value** file, the column's numbers
# as values (``label_value``), session mode only. The default is a compatibility
# default, so every command written before value files keeps its meaning.
#
# What it writes
# --------------
# - **The state** is ``--column``'s value, as it is in the file: ``participants.json``'s
#   ``Levels``, when it has them, check and describe it; without them it is
#   written as it is, and the run says so. Each ``--qualifier`` appends
#   ``/value`` (``depression/acute``); a missing qualifier is left out, a missing
#   ``--column`` value gives no row. With two qualifiers or more, two different
#   combinations of values that would write one state (``dep/yes`` from either
#   qualifier holding ``yes``) are refused, naming the columns: use distinct
#   words in each qualifier column, an explicit state such as ``unknown``, or
#   fewer qualifiers. A column read as a number, a truth value or a date is
#   refused, and so are ``participant_id`` and ``session_id``: a state is a code
#   or a word (give codes ``Levels``).
# - **In bands** (``--bands "name=low:high,..."``, ``labels.parse_bands``, the one
#   definition): the state is the band ``--column``'s number falls in, ``low``
#   inclusive and ``high`` exclusive, either end left empty to leave it open
#   (``"low=:10,high=20:"`` writes ``low`` below 10 and ``high`` from 20). A value
#   in no band gives no row, and is counted and printed. Refused: bands that
#   overlap, a band name that is not a valid state (``schema.ID_PATTERN``), a
#   column not read as numeric, and ``--kind value``. The catalogue entry's
#   ``built_from`` records the bands, each state is described by its interval,
#   and the bands enter the fingerprint ``riseup.run.check_tables`` compares.
#   The thresholds are the study's: RISE UP holds none.
# - ``--mode session`` places each row on the store's sessions, read from every
#   coverage table (``tables/sessions.read_store_sessions``): a coverage table that
#   is partial, stale or absent at any resolution refuses, naming the command that
#   finishes it, so a label file is never placed on part of a store. **With the
#   store's sessions table** (``wearables/sessions.parquet``: which participants
#   row each store session came from) each row goes to the sessions it maps to,
#   one mapping to none is counted and not written, and every row carries its
#   **occasion** (the participants row's ordinal within the person, in time
#   order: ``occasion-01``, ...). **Without it**, the participants file's
#   ``session_id`` is the store's session: every row is written, those naming a
#   session the store does not hold are counted, and none matching is refused.
#   Either way, two participants rows on one session are refused.
# - ``--mode span`` reads the reserved ``label_start``/``label_end`` columns.
# - **A value** (``--kind value``) is ``--column``'s number, read as numeric by
#   ``participants.json`` (``Format`` ``number``/``integer``, ``Units``, or the
#   file's own type; ``Minimum``/``Maximum`` checked where given): a column with
#   ``Levels`` holds codes (a state), and a text, truth-value or date column is
#   refused, and so are ``--qualifier`` and ``--mode span``. A missing value gives
#   no row; rows are placed on sessions exactly as states are, occasions included.
#   A numeric column without ``--kind value`` or ``--bands`` is refused, the
#   message naming both. The entry's ``built_from`` carries ``"kind": "value"``, it has no
#   ``states``, and ``units`` only where ``participants.json`` declares the
#   column's ``Units``. The printout gives the rows (one per session), the
#   occasions and the participants, and the values' range (``labeling.value_range``),
#   every number exact.
# - The **catalogue entry** records how the file was made: the columns, the
#   separator, the mode, how rows were placed (the sessions table by its
#   fingerprint, or the participants file's ``session_id``), a fingerprint of the
#   participants columns it was built from (``labels.participants_fingerprint``,
#   which ``riseup.run.check_tables`` compares with the file as it stands), and
#   each state's description from the ``Levels`` ("Depression; acute"), with
#   ``--description`` when given. The file is written through
#   ``labels.write_label_file``, which gates it and seals the entry with its
#   ``label_source_version``.
#
# Nothing needing judgement is done here (no cut-off on a score, no episode built
# from records): such a label is the study's to write, through the same writer.
#
# A label file the study wrote itself (``--from-file``)
# -----------------------------------------------------
# ``--from-file PATH`` takes a label file the study wrote, as a csv, tsv or
# parquet file kept anywhere (``labels.read_label_table``: UTF-8, only ``n/a`` and
# an empty cell missing, the identifiers and states read as text, the dates read
# only where written in ISO 8601, such as ``2025-02-18``)::
#
#     python -m riseup.run.labels --data-root data/MINE --labelling condition --from-file condition.csv --dry-run
#
# Its mode (``labeling.label_file_mode``) and kind (``labeling.label_file_kind``)
# are read from its columns, never given: so ``--column``, ``--qualifier``,
# ``--bands``, ``--mode`` and ``--kind`` are refused beside it (exit 2). It passes
# the checks a made file passes, the label gate (``labeling.assert_label_file``)
# and every refusal of ``labels.write_label_file``, which writes it as
# ``labels/<--labelling>.parquet`` and seals it in the catalogue. The entry records
# the file it was supplied as, by its name only (``built_by``:
# ``{labels.SUPPLIED_FROM: <file name>, "source_sha256": ...}``), its states for a
# state file, and ``--description`` when given; no ``built_from``, since no
# participants column made it. Its session ids are not checked against the store
# here: a task counts a session label matching no coverage block, and refuses
# when none matches, as for any label file.
#
# When ``PATH`` is ``labels/<--labelling>.parquet`` of this dataset itself (a file
# put there by hand, which an existing catalogue refuses until it lists it), the
# file is **sealed in place**: rewritten through the writer and catalogued,
# without ``--overwrite`` while the catalogue does not list it. A file of that
# name the catalogue already lists needs ``--overwrite``, as any existing file.
#
# Either way, writing the first catalogue of a dataset makes every other label
# file in ``labels/`` that it does not list unreadable until it is added; the
# run names them first.
#
# ``--dry-run`` reads, builds and prints every state with its rows and
# participants (a value file: its rows, occasions, participants and range), and
# writes nothing. It makes every check the write makes
# (``write_label_file(dry_run=True)``), so it refuses what the run would. A dry run and a written file both add the
# exact counts to the run's outcome record (``_entry.report``: ``state_counts``,
# ``left_out``, a value file's ``values``; with ``--from-file`` also ``kind``,
# ``supplied``, the file's name, and ``already_exists`` where the run would stop
# for want of ``--overwrite``), which the dashboard reads; the printout's counts
# are exact too.
# Holds the dataset's run marker while it writes, and asks whether it could take it
# before it reads anything, in a dry run too (``run_marker.refuse_if_held``).
# Prints counts and the states, never an identifier.
#
# Exit codes: 0 written (or a dry run), 1 refused, 2 bad arguments, or a refused
# read or a read over the byte budget, 3 the label file exists and
# ``--overwrite`` was not given, 4 another run is writing this store, or a model
# run is reading the label file (a dry run too).

from __future__ import annotations

import argparse
import sys

from riseup.run import _entry


#: What each count of ``labels.BuiltLabels.counts`` says, for the printout.
_COUNT_WORDS: dict[str, str] = {
    "no_value": "hold no value of the state column: no row",
    "no_band": "hold a value in no band: no row",
    "not_placed": "map to no store session by the sessions table: not written",
    "not_in_store": "name a session the store does not hold: written, and no unit will read them",
}


def _print_left_out_by_a_first_catalogue(root, filesystem, labelling: str) -> list[str]:
    """Name the label files a first catalogue would leave out, and return them.

    Without a catalogue every file in ``labels/`` is read as it is; once the
    writer writes one, a file it does not list is refused
    (``labels.read_labelling``). So where none exists yet, the files beside
    ``labelling`` are named before it is written, with how to add each.
    """
    from riseup.preprocessing.io import paths, processes
    from riseup.preprocessing.outcomes import labels

    if labels.read_catalogue(root, filesystem=filesystem) is not None:
        return []
    others = [str(n) for n in labels.list_labellings(root, filesystem=filesystem)["name"] if n != labelling]
    if others:
        where = paths.join(root, labels.LABELS_DIRNAME, "<name>.parquet")
        print(f"not listed     : {len(others):,} other label file(s) in labels/ ({', '.join(others)}) are read as "
              "they are only while the dataset has no catalogue; once this one is written, each is refused until "
              "it is added: " + processes.runner_command(
                  "labels", ["--data-root", str(root), "--labelling", "<name>", "--from-file", str(where)]))
    return others


def _same_file(path, target, filesystem) -> bool:
    """Whether the supplied ``path`` is the dataset's own ``target`` file (a file put in ``labels/`` by hand)."""
    import pathlib

    if filesystem is None:
        try:
            return pathlib.Path(path).resolve() == pathlib.Path(target).resolve()
        except OSError:
            return False
    return str(path).rstrip("/") == str(target).rstrip("/")


def supply(args: argparse.Namespace) -> int:
    """``--from-file``: a label file the study wrote, checked and sealed by the one writer (the notes at the top of this module)."""
    import hashlib
    import pathlib

    from riseup.preprocessing import labeling, schema
    from riseup.preprocessing.io import budget, paths, run_marker, workbench
    from riseup.preprocessing.outcomes import labels

    try:
        root, filesystem = workbench.resolve_data_root(args.data_root)
    except Exception as error:  # noqa: BLE001 -- the message is the product
        print(f"could not resolve the dataset folder: {error}", file=sys.stderr)
        return 2
    try:
        labels.check_labelling_name(args.labelling)
    except ValueError as error:
        print(f"--labelling: {error}", file=sys.stderr)
        return 2
    byte_budget = budget.budget_from_args(args)
    # A run writing the dataset, or a model run reading this label file, is seen before anything is read, in a dry
    # run too: exit 4, as when the marker is taken to write.
    run_marker.refuse_if_held(root, writes=run_marker.parts(labels=[args.labelling]), filesystem=filesystem)
    remote = paths.is_remote(args.from_file)
    if remote and filesystem is None:
        print(f"--from-file {args.from_file}: a file in a bucket is read on a dataset in a bucket; copy it to this "
              "computer, or give a local path", file=sys.stderr)
        return 2
    source = args.from_file if remote else pathlib.Path(args.from_file)
    source_fs = filesystem if remote else None
    file_name = paths.basename(source)
    target = paths.join(root, labels.LABELS_DIRNAME, f"{args.labelling}.parquet")
    try:
        if not paths.exists(source, source_fs):
            raise FileNotFoundError(f"no such file: {args.from_file}")
        message = budget.refusal(paths.size(source, source_fs), force=args.force_full_read, budget=byte_budget,
                                 root=root, hint="a label file is read whole, once")
        if message is not None:
            print(message, file=sys.stderr)
            return 2
        payload = paths.read_bytes(source, source_fs)
        rows = labels.read_label_table(source, filesystem=source_fs)
    except (OSError, ValueError) as error:  # FileNotFoundError included; a format not read; a file pandas refuses
        print(f"REFUSED: --from-file: {error}", file=sys.stderr)
        return 2
    try:
        kind = labeling.label_file_kind(rows)  # first: "a state or a number, not both" says more than the forms
        mode = labeling.label_file_mode(rows)
    except ValueError as error:
        print(f"REFUSED: {file_name}: {error}", file=sys.stderr)
        return 1

    in_place = _same_file(source, target, filesystem)
    try:
        listed = ((labels.read_catalogue(root, filesystem=filesystem) or {"files": {}})["files"]
                  .get(f"{args.labelling}.parquet")) is not None
    except ValueError as error:  # a malformed catalogue
        print(_entry.refusal_words(error), file=sys.stderr)
        return 1
    # A file put in labels/ by hand and not catalogued is sealed where it is; anything else that exists is replaced
    # only with --overwrite.
    overwrite = args.overwrite or (in_place and not listed)
    pid = schema.PARTICIPANT_ID_COLUMN
    if kind == "value":
        states = []
    else:
        stated = rows.loc[rows[schema.LABEL_STATE_COLUMN].notna()]
        grouped = stated.groupby(schema.LABEL_STATE_COLUMN, observed=True).agg(
            n_rows=(pid, "size"), n_participants=(pid, "nunique")).sort_index()
        states = [{"state": str(state), "n_rows": int(row.n_rows), "n_participants": int(row.n_participants),
                   "description": None} for state, row in grouped.iterrows()]
    entry: dict = {"built_by": {labels.SUPPLIED_FROM: file_name,
                                "source_sha256": hashlib.sha256(payload).hexdigest()}}
    if kind == "state":
        entry["states"] = [s["state"] for s in states]
    if args.description is not None:
        entry["description"] = args.description

    def refuse(error: BaseException) -> int:
        print(_entry.refusal_words(error, lead=f"{file_name}: "), file=sys.stderr)
        return 2 if isinstance(error, budget.OverBudget) else 1

    try:  # every check the write makes, nothing written: the dry run refuses what the run would
        version = labels.write_label_file(root, args.labelling, rows, mode=mode, entry=entry, filesystem=filesystem,
                                          overwrite=overwrite, dry_run=True)
        exists = False
    except FileExistsError:
        version, exists = None, True
    except (ValueError, schema.SchemaError) as error:
        return refuse(error)

    def count(n: int) -> str:
        return f"{n:,}"

    n_people = int(rows[pid].nunique())
    occasions = mode == "session" and labeling.carries_occasions(rows)
    where = {"session": "per recording session", "span": "for each dated period"}[mode]
    print(f"dataset folder : {root}")
    print(f"labelling      : labels/{args.labelling}.parquet, {mode} mode"
          + (", a value file" if kind == "value" else "")
          + (", sealed where it is" if in_place else ""))
    print(f"supplied       : {file_name}, a {'number' if kind == 'value' else 'state'} {where}"
          + (", with occasions" if occasions else ""))
    if kind == "value":
        print(f"label file     : {count(len(rows))} label row(s), one per session, of {count(n_people)} participant(s)")
        print(f"values         : {labeling.value_range(rows[schema.LABEL_VALUE_COLUMN])}")
    else:
        print(f"label file     : {count(len(rows))} label row(s) of {count(n_people)} participant(s), "
              f"{len(states)} state(s)")
        for s in states:
            print(f"  {s['state']:<40} {count(s['n_rows']):>6} row(s), {count(s['n_participants']):>5} participant(s)")

    # Exact, as the printout: the outcome record stays on this machine, and the dashboard shows it.
    _entry.report(labelling=args.labelling, mode=mode, kind=kind, supplied=file_name, dry_run=bool(args.dry_run),
                  state_counts=states, left_out={}, n_rows=int(len(rows)), n_participants=n_people,
                  **({"values": labeling.value_range(rows[schema.LABEL_VALUE_COLUMN])} if kind == "value" else {}),
                  **({"already_exists": True} if exists else {}))
    _print_left_out_by_a_first_catalogue(root, filesystem, args.labelling)
    why_exists = ("is in the catalogue already: pass --overwrite to seal it again as supplied" if in_place else
                  "exists: pass --overwrite to replace it")
    if args.dry_run:
        print(f"\n--dry-run: nothing written. Re-run without it to write labels/{args.labelling}.parquet ({version}) "
              "and its catalogue entry." if not exists else
              f"\n--dry-run: nothing written, and a run would write nothing either: labels/{args.labelling}.parquet "
              f"{why_exists}.")
        return 0
    if exists:
        print(f"\nlabels/{args.labelling}.parquet {why_exists}", file=sys.stderr)
        return _entry.EXIT_ALREADY_COMPLETE
    with run_marker.hold(root, command=_entry.command_line("labels"), filesystem=filesystem,
                         writes=run_marker.parts(labels=[args.labelling])):
        try:
            version = labels.write_label_file(root, args.labelling, rows, mode=mode, entry=entry,
                                              filesystem=filesystem, overwrite=overwrite)
        except FileExistsError:  # made meanwhile, by a run that has just ended
            print(f"\nlabels/{args.labelling}.parquet {why_exists}", file=sys.stderr)
            return _entry.EXIT_ALREADY_COMPLETE
        except (ValueError, schema.SchemaError) as error:
            return refuse(error)
    print(f"\nwrote labels/{args.labelling}.parquet ({version}) and its entry in "
          f"labels/{labels.CATALOGUE_FILENAME}, as supplied by {file_name}")
    _entry.report(labelling=args.labelling, label_source_version=version, mode=mode, kind=kind, supplied=file_name,
                  states=[s["state"] for s in states])
    return 0


def run(args: argparse.Namespace) -> int:
    missing = _entry.refuse_missing_folder(args.data_root)
    if missing is not None:
        return missing
    if args.from_file is not None:
        return supply(args)
    return make(args)


def make(args: argparse.Namespace) -> int:
    """A label file from participants columns (the notes at the top of this module)."""
    from riseup.preprocessing import labeling, schema
    from riseup.preprocessing.io import budget, paths, run_marker, workbench
    from riseup.preprocessing.outcomes import labels
    from riseup.preprocessing.tables import participants as participants_table
    from riseup.preprocessing.tables import sessions as sessions_table

    try:
        root, filesystem = workbench.resolve_data_root(args.data_root)
    except Exception as error:  # noqa: BLE001 -- the message is the product
        print(f"could not resolve the dataset folder: {error}", file=sys.stderr)
        return 2
    try:
        labels.check_labelling_name(args.labelling)
    except ValueError as error:
        print(f"--labelling: {error}", file=sys.stderr)
        return 2
    value = args.kind == "value"
    if value and args.qualifier:
        print("--qualifier qualifies a state, and --kind value writes one number per session from one column: drop "
              "--qualifier, or label the states in a file of their own", file=sys.stderr)
        return 2
    try:
        labeling.label_file_columns(args.mode, kind=args.kind)  # a span-mode value file: refused, saying why
    except ValueError as error:
        print(f"--kind value --mode span: {error}", file=sys.stderr)
        return 2
    bands = None
    if args.bands is not None:
        if value:
            print("--bands writes a state for each band of the column's values, and --kind value writes the values "
                  "themselves: drop one of them", file=sys.stderr)
            return 2
        try:
            bands = labels.parse_bands(args.bands)
        except ValueError as error:
            print(f"--bands: {error}", file=sys.stderr)
            return 2
    byte_budget = budget.budget_from_args(args)
    # As in :func:`supply`: seen before anything is read, in a dry run too.
    run_marker.refuse_if_held(root, writes=run_marker.parts(labels=[args.labelling]), filesystem=filesystem)

    def count(n: int) -> str:
        return f"{n:,}"

    def refuse(error: BaseException, lead: str = "") -> int:
        print(_entry.refusal_words(error, lead=lead), file=sys.stderr)
        return 2 if isinstance(error, budget.OverBudget) else 1

    try:
        path = participants_table.find_participants_file(root, filesystem=filesystem)
        message = budget.refusal(paths.size(path, filesystem), force=args.force_full_read, budget=byte_budget,
                                 root=root, hint="the participants file is read whole, once")
        if message is not None:
            print(message, file=sys.stderr)
            return 2
        people = participants_table.read_participants(root, filesystem=filesystem)
        participants_table.assert_participants(people)
        dictionary = participants_table.read_dictionary(root, filesystem=filesystem)
    except (FileNotFoundError, ValueError) as error:  # SchemaError included
        return refuse(error, "the participants file cannot be read: ")

    sessions = store = None
    if args.mode == "session":
        try:
            store = sessions_table.read_store_sessions(root, filesystem=filesystem, byte_budget=byte_budget,
                                                       force_full_read=args.force_full_read)
            sessions = sessions_table.read_sessions(root, filesystem=filesystem, byte_budget=byte_budget,
                                                    force_full_read=args.force_full_read)
        except (ValueError, schema.SchemaError) as error:  # over the byte budget: exit 2, as for the participants file
            return refuse(error)
        if sessions is not None:
            problems = sessions_table.check_sessions(sessions, coverage=store, participants=people)
            if problems:
                print("REFUSED: the store's sessions table does not describe this store and participants file, so "
                      "it cannot place the rows:\n  - " + "\n  - ".join(problems), file=sys.stderr)
                return 1
    try:
        built = labels.label_rows_from_columns(
            people, column=args.column, qualifiers=args.qualifier, mode=args.mode, dictionary=dictionary,
            sessions=sessions, store_sessions=None if sessions is not None else store,
            description=args.description, kind=args.kind, bands=bands)
        # Every check the write makes, nothing written: the dry run refuses what the run would.
        labels.write_label_file(root, args.labelling, built.rows, mode=built.mode, entry=built.entry,
                                filesystem=filesystem, overwrite=args.overwrite, dry_run=True)
        exists = False
    except FileExistsError:
        exists = True
    except (ValueError, schema.SchemaError) as error:
        return refuse(error)

    placed = {labels.PLACED_BY_SESSIONS_TABLE: "on the store's sessions, through its sessions table "
                                               "(wearables/sessions.parquet), each row's sessions sharing its occasion",
              labels.PLACED_BY_SESSION_ID: "on the participants file's session_id, the store's own session",
              labels.PLACED_BY_SPAN: "on the participants file's label_start/label_end spans"}[built.placed_by]
    print(f"dataset folder : {root}")
    print(f"labelling      : labels/{args.labelling}.parquet, {built.mode} mode" + (", a value file" if value else ""))
    if value:
        units = built.entry.get("units")
        print(f"value          : {args.column}, a number per session ({schema.LABEL_VALUE_COLUMN})")
        print(f"units          : {units}" if units is not None else
              f"units          : none recorded ({participants_table.DICTIONARY_FILENAME} declares no Units for "
              f"{args.column})")
    elif bands is not None:
        print(f"state          : {args.column} in bands, {labels.format_bands(bands)}"
              + "".join(f" {labels.STATE_SEPARATOR} {q}" for q in args.qualifier))
        for band in bands:
            print(f"  {band.name:<12} : {band.describe(args.column)}")
    else:
        print(f"state          : {args.column}" + "".join(f" {labels.STATE_SEPARATOR} {q}" for q in args.qualifier))
    print(f"placed         : {placed}")
    plain = list(built.unchecked)
    if value and plain:
        print(f"as written     : {args.column} has no entry in {participants_table.DICTIONARY_FILENAME}, so its values "
              "are written as they are: no Format or range checked, no Units recorded")
    elif plain:
        print(f"as written     : {', '.join(plain)} {'has' if len(plain) == 1 else 'have'} no Levels in "
              f"{participants_table.DICTIONARY_FILENAME}, so {'its' if len(plain) == 1 else 'their'} values are "
              "written as they are, unchecked and undescribed")
    print(f"participants   : {count(len(people))} row(s) of "
          f"{count(int(people[schema.PARTICIPANT_ID_COLUMN].nunique()))} participant(s) read")
    for name, (n_rows, n_people) in built.counts.items():
        if not n_rows:
            continue
        what = (f"lack the qualifier {name.split(':', 1)[1]!r}: the state is written without it"
                if name.startswith("qualifier_missing:") else
                f"hold no value of {args.column!r}: no row" if value and name == "no_value" else _COUNT_WORDS[name])
        print(f"  {count(n_rows)} row(s) of {count(n_people)} participant(s) {what}")
    n_holders = int(built.rows[schema.PARTICIPANT_ID_COLUMN].nunique())
    if value:
        print(f"label file     : {count(len(built.rows))} label row(s), one per session, of "
              f"{count(n_holders)} participant(s)")
        if built.occasions:
            n_occasions = int(built.rows[[schema.PARTICIPANT_ID_COLUMN, schema.OCCASION_COLUMN]]
                              .drop_duplicates().shape[0])
            print(f"occasions      : {count(n_occasions)} occasion(s), each session's value "
                  "its occasion's")
        print(f"values         : {labeling.value_range(built.rows[schema.LABEL_VALUE_COLUMN])}")
    else:
        print(f"label file     : {count(len(built.rows))} label row(s), "
              f"{len(built.states)} state(s)" + (", with occasions" if built.occasions else ""))
    for state in built.states.itertuples(index=False):
        description = built.descriptions.get(str(state.label_state))
        print(f"  {str(state.label_state):<40} {count(int(state.n_rows)):>6} row(s), "
              f"{count(int(state.n_participants)):>5} participant(s)" + (f"  ({description})" if description else ""))

    # Exact, as the printout: the outcome record stays on this machine, and the dashboard shows it.
    _entry.report(
        labelling=args.labelling, mode=built.mode, dry_run=bool(args.dry_run),
        state_counts=[{"state": str(row.label_state), "n_rows": int(row.n_rows),
                       "n_participants": int(row.n_participants),
                       "description": built.descriptions.get(str(row.label_state))}
                      for row in built.states.itertuples(index=False)],
        left_out={name: {"n_rows": int(n_rows), "n_participants": int(n_people)}
                  for name, (n_rows, n_people) in built.counts.items() if n_rows},
        n_rows=int(len(built.rows)), n_participants=n_holders,
        **({"kind": "value", "values": labeling.value_range(built.rows[schema.LABEL_VALUE_COLUMN])}
           if value else {}))
    _print_left_out_by_a_first_catalogue(root, filesystem, args.labelling)
    if args.dry_run:
        print(f"\n--dry-run: nothing written. Re-run without it to write labels/{args.labelling}.parquet and its "
              "catalogue entry" + (" (it exists: pass --overwrite to replace it)." if exists else "."))
        return 0
    already = f"\nlabels/{args.labelling}.parquet exists: pass --overwrite to replace it"
    if exists:
        print(already, file=sys.stderr)
        return _entry.EXIT_ALREADY_COMPLETE
    with run_marker.hold(root, command=_entry.command_line("labels"), filesystem=filesystem,
                         writes=run_marker.parts(labels=[args.labelling])):
        try:
            version = labels.write_label_file(root, args.labelling, built.rows, mode=built.mode, entry=built.entry,
                                              filesystem=filesystem, overwrite=args.overwrite)
        except FileExistsError:  # made meanwhile, by a run that has just ended
            print(already, file=sys.stderr)
            return _entry.EXIT_ALREADY_COMPLETE
        except (ValueError, schema.SchemaError) as error:
            return refuse(error)
    print(f"\nwrote labels/{args.labelling}.parquet ({version}) and its entry in "
          f"labels/{labels.CATALOGUE_FILENAME}")
    _entry.report(labelling=args.labelling, label_source_version=version, mode=built.mode,
                  states=list(built.descriptions), **({"kind": "value"} if value else {}))
    return 0


def build_parser() -> argparse.ArgumentParser:
    """The runner's command line, one definition."""
    from riseup.preprocessing import labeling
    from riseup.preprocessing.io import budget
    from riseup.preprocessing.outcomes import labels

    parser = argparse.ArgumentParser(description=_entry.help_description(__doc__, "labels"),
                                     formatter_class=_entry.CommandHelpFormatter)
    parser.add_argument("--data-root", required=True, type=_entry.dataset_root, 
                        help="The dataset folder: a local path or a gs:// address.")
    parser.add_argument("--labelling", required=True, metavar="NAME",
                        help="The label file's name: it is written as labels/NAME.parquet.")
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--column", metavar="COLUMN",
                        help="The column of the participants file whose values become the labels.")
    source.add_argument("--from-file", default=None, metavar="PATH",
                        help="A label file you wrote, csv, tsv or parquet, kept anywhere: checked as a made one is "
                             "and written as labels/NAME.parquet, its mode and kind read from its columns. PATH may "
                             "be labels/NAME.parquet itself, which is then added to the catalogue where it is.")
    parser.add_argument("--qualifier", action="append", default=[], metavar="COLUMN",
                        help=f"A column of the participants file whose value is added to each category, after a "
                             f"{labels.STATE_SEPARATOR}; a missing value is left out. Give it again for more, in "
                             "order.")
    parser.add_argument("--mode", default=None, choices=list(labeling.LABEL_FILE_MODES),
                        help="What a label belongs to. session: a recording session. span: the period from "
                             "label_start to label_end in the participants file. Required with --column; refused "
                             "with --from-file, whose columns say it.")
    parser.add_argument("--bands", default=None, metavar="NAME=LOW:HIGH,...",
                        help="Cut the column's numbers into named categories: each band name=low:high, low included "
                             "and high not, either end left empty to leave it open (\"low=:10,high=20:\"). A value in "
                             "no band gives no label. The thresholds are yours: there is no default.")
    parser.add_argument("--kind", choices=list(labeling.LABEL_KINDS), default=None,
                        help=f"With --column. {_DEFAULT_KIND} (the default): the column's values are categories. "
                             "value: they are numbers, one for each session (--mode session only). Refused with "
                             "--from-file, whose columns say it.")
    parser.add_argument("--description", default=None, metavar="TEXT",
                        help="A sentence saying what the labels are, kept in the catalogue.")
    parser.add_argument("--overwrite", action="store_true", help="Replace an existing label file of this name.")
    parser.add_argument("--dry-run", action="store_true",
                        help="Build and check the file, print every category with its counts, and write nothing.")
    budget.add_budget_arguments(parser)
    return parser


#: The kind a label file made from a column takes when ``--kind`` is not given.
_DEFAULT_KIND: str = "state"

#: The flags that say how a column becomes a label file: refused with ``--from-file``, whose columns say it.
_COLUMN_FLAGS: tuple[tuple[str, str], ...] = (("qualifier", "--qualifier"), ("bands", "--bands"), ("mode", "--mode"),
                                               ("kind", "--kind"))


def get_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse ``argv``: a label file from a column names its mode, and takes the kind's default; one from a file
    takes none of the column's flags, since its columns say its mode and kind."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.from_file is not None:
        given = [flag for name, flag in _COLUMN_FLAGS if getattr(args, name)]
        if given:
            parser.error(f"--from-file reads the label file's mode and kind from its columns, and takes no "
                         f"{', '.join(given)}: those say how a participants column becomes one")
        return args
    if args.mode is None:
        parser.error("the following arguments are required with --column: --mode")
    if args.kind is None:
        args.kind = _DEFAULT_KIND
    return args


def main(argv: list[str] | None = None) -> int:
    """Console entry point: parse ``argv`` and run. Returns the exit code."""
    return _entry.run_main("labels", run, get_args, argv)


if __name__ == "__main__":
    raise SystemExit(main())
