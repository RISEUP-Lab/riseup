"""Choose who models are trained on and who they are judged on: write a split.

Draws a split from the participants of the folder's canonical tables, balanced
on a label or on columns of the participants file if you ask, or takes one
your study drew (--from-file). It is frozen under a name, in splits/, with a
record of who is in which set, so that every analysis that uses the name uses
the same people.

--n-folds deals the people into folds, for cross-validation. --fractions draws
one training, one model-selection and one evaluation set. A draw needs one of
them, or both. Nobody is kept for pre-training a model unless you ask. Start
with --dry-run: it prints every count, and writes nothing.

examples:
  # Five folds, balanced on a label file and on sex; writes nothing.
  python -m riseup.run.split --data-root my-study --name by_condition --n-folds 5 --stratify-labelling condition --stratify-column sex --dry-run

  # A training, a model-selection and an evaluation set.
  python -m riseup.run.split --data-root my-study --name holdout --fractions fit=0.6,select=0.2,evaluate=0.2

  # A split your study drew.
  python -m riseup.run.split --data-root my-study --name theirs --from-file theirs.csv
"""

# For developers (the docstring above is the command's --help description, shown as written):
#
# Draw a participant split over a store's cohort, or freeze one a study supplies, under a name.
#
# A supervised task scores the people of a **frozen split**'s ``pretrain_held_out``
# set, the people held out from pre-training, fold by fold (``riseup.models.tasks``).
# A split reaches ``splits/<name>.parquet`` and its record ``splits/<name>.frozen.json`` one way only, through
# ``split_files.freeze_split``, so every split passes one gate and carries one
# record. Three ways in::
#
#     python -m riseup.run.split --data-root data/MINE --name mine_v1 --n-folds 5 --dry-run   # draw parts
#     python -m riseup.run.split --data-root data/MINE --name mine_v1 --n-folds 5 \
#         --stratify-labelling condition --stratify-column sex --missing sex=stratum   # draw, balanced
#     python -m riseup.run.split --data-root data/MINE --name mine_v1 \
#         --fractions fit=0.6,select=0.2,evaluate=0.2                                  # task sets, no parts
#     python -m riseup.run.split --data-root data/MINE --name theirs_v1 --from-file theirs.tsv
#     python -m riseup.run.split --data-root data/MINE --name mine_v1 --add-subsets    # task sets from folds
#
# Drawing
# -------
# The participants are the canonical store's: the ``participant_id`` of the epochs
# shard index (a sharded store; no shard is opened), or of the coverage table (a
# single-file store; that read is priced and refused above the byte budget).
# ``splits.draw_split`` puts each in ``pretrain_fit``, ``pretrain_select`` or
# ``pretrain_held_out`` by a seeded hash, then deals ``pretrain_held_out`` into *K*
# **parts** (outer folds, ``task_fold``) and cuts its **task sets** (``task_set``:
# an analysis's training, model-selection and evaluation sets), as asked.
#
# **A draw names its parts, its fractions, or both**: ``--n-folds K`` (at least 2, any value the cohort
# supports; **no default**) deals *K* parts within one person of each other, and
# ``--fractions fit=a,select=b,evaluate=c`` (summing to 1; decimals or ratios
# such as ``1/3``) draws the task sets person by person, within each stratum,
# with the draw's seed + 2 (``splits.draw_subsets``): each task set holds its share
# of every stratum rounded down or up, so its total over ``pretrain_held_out`` can differ from
# N·f by up to the number of strata (each stratum reaches every task set it can). A
# split drawn from fractions alone has no parts, so nothing cross-validates over
# it. Without ``--fractions``,
# the task sets are made from whole parts by the default mapping from 3 parts
# up (part 0 evaluates, part 1 selects, the rest fit; ``--no-subsets`` skips them;
# ``--add-subsets`` below chooses another mapping).
#
# **The other settings have recorded defaults**, printed and written into the
# freeze record, a default marked ``(default)``: ``--pretrain-held-out-fraction 1`` and
# ``--pretrain-select-fraction 0`` (everyone in ``pretrain_held_out``: nobody is reserved for
# pre-training, the supervised case; pre-training is a deliberate choice of fractions),
# ``--seed 0``, ``--fold-rule dealt`` with parts (part sizes within one person of each other; ``hash`` gives each person
# the part of their own hash, stable as a cohort grows), and
# the default mapping. ``--name`` is required.
#
# **Balancing.** ``--stratify-labelling L``: each person's stratum is the sorted
# set of states they hold in ``labels/L.parquet`` (``unlabelled`` for a person with
# no row), so balancing on states balances any class mapping built from them. A
# value label file (``label_value``, a number per session) holds no states, so it
# is refused here: stratifying on a value is not built.
# ``--stratify-column C`` (repeatable): a **per-person** participants column
# (``tables/participants.participant_column``: the same value on
# every row of a person, refused otherwise), categorical as it is (a column read
# as text, with no ``Levels`` and no ``Units``, is refused: list its categories
# under ``Levels``), numeric only with bins: quantiles over the people split
# (``year_of_birth:q3``) or cut points (``year_of_birth:1960,1975,1990``).
# ``--missing C=refuse|stratum|exclude``
# says what a missing value does (``refuse`` by default): its own stratum, or the
# person leaves the split (written with an empty ``pretrain_set``, counted). The strata
# are the combinations, dealt to the parts and cut by the fractions. The deal
# holds each combined stratum and each group of the **first** source within one
# person per part; a second or later source is balanced only approximately, so on
# a small cohort balance on at most one column beside a labelling. Each
# source's balance per part, and per task set drawn from fractions, is printed
# after the draw, with a warning for a stratum smaller than *K* or missing from a
# task set (a warning is printed and recorded in the same words, plain ones the
# dashboard shows as they are: *part*, *dataset*, *analysis*).
# **A class that could reach every part and does not is refused**: a candidate
# class is a state of the ``--stratify-labelling`` labelling, and after the deal
# a state with at least *K* holders (at least three, for the task sets drawn from
# fractions) that misses a part (or task set) is refused, named with its holders
# and what it misses (``splits.missed_classes``). A state with fewer holders
# cannot reach every part by construction: it is warned about, since the split
# cannot know whether a task will take it as a class (a task that does is
# refused when its experiment is planned). A stratum (a column's value, a
# combination of sources) is a balancing device, not a class, and is only warned
# about. Without ``--stratify-labelling`` no class is known, so nothing is
# refused here. Dealt
# parts are **not stable when the cohort grows**; a split is frozen once, so this
# matters only when it is drawn again.
#
# The record's ``provenance`` holds every value used: ``strategy``, the seed, the
# membership fractions, *K* and the fold rule (null without parts), each
# balancing source (a labelling with its ``label_source_version``; a column with
# its bins, missing policy and a fingerprint of its values), the excluded count,
# the task sets' source (``subsets``, the mapping from parts; ``fractions``, the
# task sets' fractions), and which values were defaults. No id moves:
# ``splits.frozen_split_id`` hashes the membership, never the provenance.
#
# A supplied split
# ----------------
# ``--from-file PATH`` (tsv, csv or parquet) freezes a split a study drew:
# ``participant_id`` required, ``pretrain_set``, ``task_fold`` and ``task_set``
# optional (checked as a reader checks them), other columns carried. A file
# without ``pretrain_set`` holds everyone it lists out of pre-training
# (``split_files.check_split_frame`` adds the column, ``pretrain_held_out`` on
# every row, and the printout says so), so it freezes to the same split as the
# file with that column. A store
# participant the file does not list is refused, with a count, unless
# ``--outside-split`` writes them with an empty ``pretrain_set`` (in no set; counted and
# recorded); a file participant the store does not hold is counted and kept.
# ``--matched-sets PATH`` freezes the study's matched sets with it, checked as a
# reader checks them (the file priced like the split's). Provenance
# ``{"strategy": "supplied", "source": <file name>, "source_sha256": ...}``, with
# ``matched_sets_source`` and ``matched_sets_sha256`` when sets are supplied. The
# file's rows pass the split's gate (``split_files.check_split_frame``) before
# anything else, so a refusal names the file as supplied.
#
# Freezing
# --------
# A name already frozen with the same assignment, folds and task sets is left as it
# is (nothing written); with others it is refused unless ``--overwrite``, which
# keeps the previous record beside the new one. A split the package did not freeze
# is refused even with ``--overwrite``. ``--dry-run`` makes every check the real
# run makes (the freeze's included, ``freeze_split(dry_run=True)``) and writes
# nothing, so it refuses what the run would and says when the name is already
# frozen identically. Holds the dataset's run marker while it writes, and asks
# whether it could take it before it reads anything, in a dry run too
# (``run_marker.refuse_if_held``). Prints counts
# only, never an identifier, and every count exactly. A draw, dry or not, adds its
# counts to the run's outcome record (``_entry.report``: the sets, parts and task
# sets, each source's balance per part and per task set drawn from fractions,
# and the warnings, each with its facts in ``warning_facts``), exact, for the
# dashboard's Study design tab, which words them itself; so does a supplied file
# (the sets, parts and task sets as the file gives them, the people listed,
# those put in no set by ``--outside-split`` and those the store does not hold,
# and the warnings with their facts).
#
# Adding task sets
# ----------------
# ``--add-subsets`` gives a frozen split its **task sets** -- each ``pretrain_held_out``
# participant's part in the holdout: ``task_fit``, ``task_select`` or
# ``task_evaluate`` -- made from the outer folds it already has, whole folds only,
# supplied folds included::
#
#     python -m riseup.run.split --data-root data/MINE --name mine_v1 \
#         --add-subsets fit=0-2,select=3,evaluate=4 --dry-run
#
# ``--add-subsets`` alone takes the default mapping (``splits.default_subset_mapping``);
# whichever is used is printed and written into the freeze record. Nothing else
# about the split moves, so adding task sets needs no ``--overwrite``, on a split
# the package did not freeze too (``split_files.add_subsets``). The same task sets
# again write nothing; other task sets, once frozen, are refused on a split the
# package did not freeze or one with matched sets, and need ``--overwrite`` on any
# other. A draw's or a supplied file's
# flags are refused here, ``--n-folds`` and ``--fractions`` among them: a split
# drawn from fractions alone has no parts to make task sets from, and is refused.
#
# Exit codes: 0 done (or already frozen identically, or a dry run), 1 refused,
# 2 bad arguments or a refused read, 4 another run is writing this store, or a
# model run is reading the split (a dry run too, and a split already frozen
# identically).

from __future__ import annotations

import argparse
import sys

from riseup.run import _entry

#: Each person's stratum when they hold no row of the stratifying labelling.
UNLABELLED_STRATUM: str = "unlabelled"

#: What joins a person's sorted states into one stratum label.
_STRATUM_JOIN: str = " + "

#: The places a split puts its ``pretrain_held_out`` people, in the words the warnings use
#: (``splits.missed_classes``' ``places``): the warnings are printed and added to the outcome record as they are,
#: so they say *part* for an outer fold, *dataset* for the store and *analysis* for a task. The record also holds each warning's facts
#: (``warning_facts``), from which the dashboard's Study design tab words them in its own vocabulary.
_PLACE_WORDS: dict[str, str] = {"parts": "parts", "subsets": "task sets"}


def store_participants(root, *, filesystem, byte_budget, force_full_read) -> list[str]:
    """The canonical store's participants, from the epochs shard index, else the coverage table (priced).

    Raises
    ------
    ValueError
        No epochs table; a single-file coverage read over the byte budget (``io.budget.OverBudget``).
    """
    from riseup.preprocessing import schema
    from riseup.preprocessing.io import budget, canonical

    lengths = canonical.available_epoch_lengths(root, filesystem=filesystem)
    if not lengths:
        raise ValueError("the store holds no epochs table, so it has no cohort to split")
    ids: set[str] = set()
    for length in lengths:
        index = canonical.read_shard_index(root, "epochs", epoch_length_s=length, filesystem=filesystem)
        if index is not None:
            ids |= set(index[schema.PARTICIPANT_ID_COLUMN].astype(str))
            continue
        message = budget.refusal(
            budget.table_bytes(root, table="coverage", filesystem=filesystem, epoch_length_s=length),
            force=force_full_read, budget=byte_budget, root=root,
            hint="the coverage table of a single-file store is read once, for its ids")
        if message is not None:
            raise budget.OverBudget(message)
        coverage = canonical.read_canonical_tables(
            root, tables=["coverage"], epoch_length_s=length, columns=[schema.PARTICIPANT_ID_COLUMN],
            require_complete=True, filesystem=filesystem, progress=False)["coverage"]
        ids |= set(coverage[schema.PARTICIPANT_ID_COLUMN].astype(str))
    return sorted(ids)


def states_by_person(rows, participant_ids) -> dict[str, list[str]]:
    """Each participant's states in a label file's ``rows``, sorted (the classes a draw must deal to every part);
    a person with no row is absent.

    The one grouping of the rows: :func:`strata_from_labelling` builds each
    person's stratum from it.

    Parameters
    ----------
    rows : pandas.DataFrame
        A label file's rows (either mode): ``participant_id`` and ``label_state``.
    participant_ids : iterable of str
        The cohort.
    """
    held = rows.groupby(rows["participant_id"].astype(str))["label_state"].agg(lambda s: sorted(set(map(str, s))))
    return {pid: list(held[pid]) for pid in map(str, participant_ids) if pid in held.index}


def strata_from_labelling(rows, participant_ids, *, states: dict[str, list[str]] | None = None) -> dict[str, str]:
    """Each participant's stratum: the sorted set of states they hold in ``rows``, or ``unlabelled``.

    Parameters
    ----------
    rows : pandas.DataFrame
        A label file's rows (either mode): ``participant_id`` and ``label_state``.
    participant_ids : iterable of str
        The cohort.
    states : dict, optional
        :func:`states_by_person` of the same rows, when the caller has it, so the rows are grouped once.
    """
    held = states_by_person(rows, participant_ids) if states is None else states
    return {pid: _STRATUM_JOIN.join(held[pid]) if pid in held else UNLABELLED_STRATUM
            for pid in map(str, participant_ids)}


def _refuse_if_held(root, name: str, filesystem) -> None:
    """Refuse (exit 4) while another run is writing the dataset, or a model run is reading split ``name``: seen before
    anything is read, in a dry run too, as when the marker is taken to write."""
    from riseup.preprocessing.io import run_marker

    run_marker.refuse_if_held(root, writes=run_marker.parts(splits=[name]), filesystem=filesystem)


def add_subsets(args: argparse.Namespace) -> int:
    """``--add-subsets``: a frozen split's task sets from its folds, printed, then frozen (the notes at the top of this module)."""
    from riseup.preprocessing.io import budget, run_marker, workbench
    from riseup.preprocessing.outcomes import split_files, splits

    try:
        root, filesystem = workbench.resolve_data_root(args.data_root)
    except Exception as error:  # noqa: BLE001 -- the message is the product
        print(f"could not resolve the dataset folder: {error}", file=sys.stderr)
        return 2
    _refuse_if_held(root, args.name, filesystem)
    byte_budget = budget.budget_from_args(args)

    def count(n: int) -> str:
        return f"{n:,}"

    try:
        frozen = split_files.read_frozen_split(root, args.name, filesystem=filesystem, byte_budget=byte_budget,
                                               force_full_read=args.force_full_read)
        n_folds = int(frozen.task_folds.max()) + 1 if splits.TASK_FOLD_COLUMN in frozen.frame.columns else 0
        # A split without folds is refused by subsets_from_frozen_folds, with the reason, whatever the mapping.
        mapping = splits.parse_subset_mapping(args.add_subsets, n_folds) if args.add_subsets and n_folds else None
        frame, used = split_files.subsets_from_frozen_folds(frozen, mapping, replace=args.overwrite)
    except (FileNotFoundError, ValueError) as error:
        print(_entry.refusal_words(error), file=sys.stderr)
        return 1

    held_out = frame.loc[splits.in_set(frame, splits.PRETRAIN_HELD_OUT)]
    print(f"dataset folder : {root}")
    print(f"split          : {args.name}, frozen, {n_folds} outer folds over {count(len(held_out))} participants held "
          "out from pre-training")
    print(f"task sets      : from whole folds, {splits.format_subset_mapping(used)}"
          + ("  (the default mapping)" if mapping is None else ""))
    for name in splits.TASK_SETS:
        folds = f"fold{'s' if len(used[name]) > 1 else ''} " + ", ".join(str(f) for f in used[name])
        n = int((held_out[splits.TASK_SET_COLUMN] == name).sum())
        print(f"  {name:<14}: {folds:<16} {count(n)} participants")

    new_hash = splits.subset_assignment_hash(splits.subsets_from_frame(frame))
    if args.dry_run:
        try:  # every check the real run makes, nothing written: a dry run refuses what it would
            split_files.add_subsets(root, args.name, used, filesystem=filesystem, byte_budget=byte_budget,
                                    force_full_read=args.force_full_read, overwrite=args.overwrite, dry_run=True)
        except ValueError as error:
            print(_entry.refusal_words(error), file=sys.stderr)
            return 1
        print(f"\n--dry-run: nothing written. Re-run without it to add these task sets to splits/{args.name}.parquet "
              "and its freeze record.")
        return 0
    if frozen.subsets_frozen and frozen.subset_assignment_hash == new_hash:
        print(f"\nsplit {args.name!r} already holds these task sets ({new_hash}), frozen: nothing written")
        record = frozen.record
    else:
        with run_marker.hold(root, command=_entry.command_line("split"), filesystem=filesystem,
                             writes=run_marker.parts(splits=[args.name])):
            try:
                record = split_files.add_subsets(root, args.name, used, filesystem=filesystem, byte_budget=byte_budget,
                                                 force_full_read=args.force_full_read, overwrite=args.overwrite)
            except ValueError as error:
                print(_entry.refusal_words(error), file=sys.stderr)
                return 1
        where = split_files.record_file_in_force(root, args.name, filesystem=filesystem)
        print(f"\nsplit {args.name!r}: task sets {record[split_files.SUBSET_RECORD_KEY]} frozen beside assignment "
              f"{record['assignment_hash']} and folds {record.get(split_files.FOLD_RECORD_KEY)}")
        print(f"record         : splits/{where} (the previous record kept beside it)")
    _entry.report(split=args.name, assignment_hash=record["assignment_hash"],
                  fold_assignment_hash=record.get(split_files.FOLD_RECORD_KEY),
                  subset_assignment_hash=record.get(split_files.SUBSET_RECORD_KEY),
                  subsets=splits.format_subset_mapping(used))
    return 0


def _count(n) -> str:
    """A count as the split runner prints it: exact."""
    return f"{int(n):,}"


def _balance(frame, strata, column):
    """One balancing source's held-out participants per stratum (rows) and part or task set (``column``)."""
    import pandas as pd

    from riseup.preprocessing.outcomes import splits

    held_out = frame.loc[splits.in_set(frame, splits.PRETRAIN_HELD_OUT)]
    parts = held_out.set_index(held_out["participant_id"].astype(str))[column]
    held = strata.reindex(parts.index)
    return pd.crosstab(held.fillna("(excluded)").to_numpy(), parts.to_numpy())


def _print_balance(frame, sources, *, column, cells, per, count) -> None:
    """Each balancing source's strata per part or per task set (``column``), over the held-out participants."""
    for name, strata in sources:
        print(f"balance on {name} (held-out participants per {per}):")
        for stratum, row in _balance(frame, strata, column).iterrows():
            shown = ", ".join(f"{count(row.get(k, 0))}" for k in cells)
            print(f"  {str(stratum):<36}: {shown}")


def _balance_record(frame, sources, *, column, cells) -> list[dict]:
    """:func:`_balance` of every source as rows, exact, for the run's outcome record (the dashboard reads it)."""
    rows = []
    for name, strata in sources:
        for stratum, row in _balance(frame, strata, column).iterrows():
            rows.extend({"source": name, "stratum": str(stratum), "where": str(k),
                         "n_participants": int(row.get(k, 0))} for k in cells)
    return rows


def draw(args: argparse.Namespace) -> int:
    """Draw a split over the store's participants, balanced as asked, and freeze it (the notes at the top of this module)."""
    import pandas as pd

    from riseup.preprocessing import schema
    from riseup.preprocessing.io import budget, run_marker, workbench
    from riseup.preprocessing.outcomes import labels, split_files, splits
    from riseup.preprocessing.tables import participants as participants_table

    try:
        root, filesystem = workbench.resolve_data_root(args.data_root)
    except Exception as error:  # noqa: BLE001 -- the message is the product
        print(f"could not resolve the dataset folder: {error}", file=sys.stderr)
        return 2
    _refuse_if_held(root, args.name, filesystem)
    byte_budget = budget.budget_from_args(args)
    count = _count

    try:
        ids = store_participants(root, filesystem=filesystem, byte_budget=byte_budget,
                                 force_full_read=args.force_full_read)
    except ValueError as error:
        print(_entry.refusal_words(error), file=sys.stderr)
        return 2

    sources: list[tuple[str, pd.Series]] = []
    names: list[str] = []  # each source's name in a warning's facts: the label file's, or the column
    balanced_on: list[dict] = []
    stratified_on = None
    classes = None
    if args.stratify_labelling is not None:
        try:
            labelling = labels.read_labelling(root, args.stratify_labelling, filesystem=filesystem,
                                              byte_budget=byte_budget, force_full_read=args.force_full_read)
        except (FileNotFoundError, ValueError) as error:
            print(_entry.refusal_words(error, lead="the labelling to stratify on cannot be read: "), file=sys.stderr)
            return 2
        if labelling.kind != "state":
            print(f"REFUSED: labels/{args.stratify_labelling}.parquet is a {labelling.kind} label file (a number per "
                  "session, label_value), and --stratify-labelling balances the parts on each person's set of "
                  "states (label_state). Stratifying a split on a value is not built: balance on a per-person "
                  "participants column instead (--stratify-column C:q3 bins a numeric one), or on a state "
                  "labelling", file=sys.stderr)
            return 1
        classes = states_by_person(labelling.rows, ids)
        by_person = strata_from_labelling(labelling.rows, ids, states=classes)
        sources.append((f"labels/{args.stratify_labelling}.parquet",
                        pd.Series(by_person, dtype="string").reindex(ids)))
        names.append(args.stratify_labelling)
        stratified_on = {"labelling": args.stratify_labelling,
                         "label_source_version": labelling.label_source_version}
        balanced_on.append(dict(stratified_on))
    if args.stratify_column:
        try:
            people = participants_table.read_participants(root, filesystem=filesystem)
            participants_table.assert_participants(people)
            dictionary = participants_table.read_dictionary(root, filesystem=filesystem)
        except (FileNotFoundError, ValueError) as error:  # SchemaError included
            print(f"REFUSED: the participants file cannot be read: {error}", file=sys.stderr)
            return 2
        no_row = sorted(set(ids) - set(people[schema.PARTICIPANT_ID_COLUMN].astype(str)))
        for text in args.stratify_column:
            column, bins = splits.parse_balance_column(text)
            try:
                read = participants_table.participant_column(people, column, dictionary=dictionary,
                                                             per_person=True)
                # A store participant with no participants row has no value: the missing policy decides.
                strata, record = splits.column_strata(
                    read.values.reindex(pd.Index(ids, dtype="string")), column=column, kind=read.kind, bins=bins,
                    missing=args.missing.get(column, splits.DEFAULT_MISSING_POLICY))
            except ValueError as error:  # ParticipantColumnError included
                print(f"REFUSED: {error}" + (f" ({count(len(no_row))} of the store's participants have no "
                                             "participants row at all)" if no_row else ""), file=sys.stderr)
                return 1
            record["n_no_participants_row"] = len(no_row)
            sources.append((column, strata))
            names.append(column)
            balanced_on.append(record)
    strata = splits.combine_strata([s for _, s in sources]) if sources else None
    excluded = [] if strata is None else sorted(strata.index[strata.isna().to_numpy(dtype=bool)].astype(str))

    fractions = args.fractions
    mapping = None
    if fractions is None and not args.no_subsets and args.n_folds >= 3:
        mapping = splits.default_subset_mapping(args.n_folds)
    try:
        frame = splits.draw_split(
            ids, pretrain_held_out_fraction=args.pretrain_held_out_fraction,
            pretrain_select_fraction=args.pretrain_select_fraction, seed=args.seed,
            n_folds=args.n_folds, fold_rule=args.fold_rule, fractions=fractions, subset_mapping=mapping,
            excluded=excluded, strata=None if strata is None else {str(k): str(v) for k, v in strata.dropna().items()},
            classes=classes)
    except ValueError as error:
        print(_entry.refusal_words(error), file=sys.stderr)
        return 1

    def mark(name: str) -> str:
        return " (default)" if name in args.defaults else ""

    held_out = frame.loc[splits.in_set(frame, splits.PRETRAIN_HELD_OUT)]
    print(f"dataset folder : {root}")
    print(f"participants   : {count(len(ids))}" + (f", {count(len(excluded))} excluded by a missing value "
                                                  "(in no set)" if excluded else ""))
    print(f"draw           : seed {args.seed}{mark('seed')}, held-out fraction {args.pretrain_held_out_fraction:g}"
          f"{mark('pretrain_held_out_fraction')}, pre-training selection fraction {args.pretrain_select_fraction:g}"
          f"{mark('pretrain_select_fraction')}")
    for name in splits.PRETRAIN_SETS:
        print(f"  {name:<17}: {count(int(splits.in_set(frame, name).sum()))}")
    if args.n_folds is not None:
        folds = frame[splits.TASK_FOLD_COLUMN].value_counts().sort_index()
        print(f"outer folds    : {args.n_folds} over the held-out participants, {args.fold_rule}{mark('fold_rule')} ("
              + ", ".join(f"fold {int(k)}: {count(int(n))}" for k, n in folds.items()) + ")")
    else:
        print("outer folds    : none (no --n-folds: the task sets are drawn from fractions alone, so nothing "
              "cross-validates over parts)")
    if fractions is not None:
        print(f"task sets      : drawn from fractions {splits.format_fractions(fractions)}, person by person"
              + (" within each stratum" if sources else "") + f" (seed {args.seed} + 2)")
        for name in splits.TASK_SETS:
            print(f"  {name:<14}: {int((held_out[splits.TASK_SET_COLUMN] == name).sum())} participants")
    elif mapping is not None:
        print(f"task sets      : {splits.format_subset_mapping(mapping)} (the default mapping)"
              f"{mark('subsets')}")
    else:
        print("task sets      : none" + (" (--no-subsets)" if args.no_subsets else
                                        " (made from whole folds, they need 3 folds or more)"))
    # Every value the record holds for each balancing source, printed.
    for i, record in enumerate(balanced_on):
        lead = "balancing      : " if i == 0 else " " * len("balancing      : ")
        if "labelling" in record:
            print(f"{lead}labels/{record['labelling']}.parquet, label_source_version {record['label_source_version']}")
            continue
        bins = record["bins"]
        how = ("as it is" if bins is None else
               f"in bins at {', '.join(splits.format_edges(bins['edges']))} ({bins['rule']})")
        print(f"{lead}{record['column']}: {record['kind']}, {how}; missing: {record['missing']} "
              f"({count(record['n_missing'])} missing); fingerprint {record['fingerprint']}")
    stratum_misses = [] if strata is None else splits.missed_strata(
        frame, strata.dropna().to_dict(), n_folds=args.n_folds, with_subsets=fractions is not None)
    warned: list[str] = []
    warned_facts: list[dict] = []

    def warn(text: str, **facts) -> None:
        warned.append(text)
        warned_facts.append({"text": text, **facts})
        print(f"  warning: {text}")

    def stratum_values(stratum: str) -> list[dict]:
        """Each source's value making up ``stratum``, read off one person who holds it."""
        holder = strata.index[(strata == stratum).fillna(False).to_numpy(dtype=bool)][0]
        return [{"name": name, "value": str(series[holder])} for name, (_, series) in zip(names, sources)]

    if sources and args.n_folds is not None:
        _print_balance(frame, sources, column=splits.TASK_FOLD_COLUMN, cells=range(args.n_folds), per="fold",
                       count=count)
        # A stratum is a balancing device, not a class: one smaller than K is warned.
        for miss in (m for m in stratum_misses if m["places"] == "parts"):
            warn(f"stratum {miss['stratum']!r} holds {count(int(miss['size']))} held-out participant(s), "
                 f"fewer than the {args.n_folds} parts: some parts hold none of it",
                 kind="stratum", values=stratum_values(miss["stratum"]), size=int(miss["size"]), places="parts",
                 of=int(args.n_folds), missed=[int(m) for m in miss["missed"]])
    if classes is not None:
        # A state with fewer holders than places cannot reach every one; a task taking it as a class is
        # refused when its experiment is planned. Subsets made from whole folds miss a
        # state only where its folds do, so they are named with the folds rather than warned apart.
        misses = splits.missed_classes(frame, classes, n_folds=args.n_folds,
                                       with_subsets=splits.TASK_SET_COLUMN in frame.columns)
        by_folds = {m["state"]: m["missed"] for m in misses if m["places"] == "subsets" and mapping is not None}
        for miss in misses:
            if miss["refused"] or (miss["places"] == "subsets" and mapping is not None):
                continue  # refused by the draw already; or named with the folds below
            if miss["places"] == "parts":
                where = f"part(s) {', '.join(map(str, miss['missed']))}"
                if miss["state"] in by_folds:
                    where += f", so none of {', '.join(by_folds[miss['state']])} (the task sets made from parts)"
            else:
                where = ", ".join(miss["missed"])
            warn(f"state {miss['state']!r} of the label file {args.stratify_labelling!r} is held by "
                 f"{miss['holders']} held-out participant(s), fewer than the {miss['of']} "
                 f"{_PLACE_WORDS[miss['places']]}, "
                 f"and is in none of {where}: an analysis taking it as a class is refused before it runs",
                 kind="category", label_file=args.stratify_labelling, category=str(miss["state"]),
                 size=int(miss["holders"]), places=miss["places"], of=int(miss["of"]),
                 missed=[int(m) if miss["places"] == "parts" else str(m) for m in miss["missed"]],
                 missed_sets=[str(m) for m in by_folds.get(miss["state"], [])] if miss["places"] == "parts" else [])
    if sources and fractions is not None:
        _print_balance(frame, sources, column=splits.TASK_SET_COLUMN, cells=splits.TASK_SETS,
                       per="task set: fit, select, evaluate", count=str)
        for miss in (m for m in stratum_misses if m["places"] == "subsets"):
            warn(f"stratum {miss['stratum']!r} holds {miss['size']} held-out participant(s), none of them "
                 f"in {', '.join(miss['missed'])}",
                 kind="stratum", values=stratum_values(miss["stratum"]), size=int(miss["size"]), places="subsets",
                 of=int(miss["of"]), missed=[str(m) for m in miss["missed"]])
    # Exact, as the printout: the outcome record stays on this machine, and the dashboard shows it.
    _entry.report(
        split=args.name, dry_run=bool(args.dry_run), n_participants=len(ids), n_excluded=len(excluded),
        sets={name: int(splits.in_set(frame, name).sum()) for name in splits.PRETRAIN_SETS},
        parts=({} if args.n_folds is None else
               {str(int(k)): int(n) for k, n in frame[splits.TASK_FOLD_COLUMN].value_counts().sort_index().items()}),
        subsets=({} if splits.TASK_SET_COLUMN not in frame.columns else
                 {name: int((held_out[splits.TASK_SET_COLUMN] == name).sum()) for name in splits.TASK_SETS}),
        balance=([*(_balance_record(frame, sources, column=splits.TASK_FOLD_COLUMN, cells=range(args.n_folds))
                    if args.n_folds is not None else []),
                  *(_balance_record(frame, sources, column=splits.TASK_SET_COLUMN, cells=splits.TASK_SETS)
                    if fractions is not None else [])] if sources else []),
        warnings=warned, warning_facts=warned_facts)

    provenance = {
        "strategy": splits.DEFAULT_STRATEGY,
        "seed": int(args.seed),
        "pretrain_held_out_fraction": float(args.pretrain_held_out_fraction),
        "pretrain_select_fraction": float(args.pretrain_select_fraction),
        "n_folds": None if args.n_folds is None else int(args.n_folds),
        "fold_rule": args.fold_rule,
        "stratified_on": stratified_on,
        "balanced_on": balanced_on,
        "n_excluded": len(excluded),
        "subsets": None if mapping is None else {k: list(v) for k, v in mapping.items()},
        "defaults": sorted(args.defaults),
    }
    subsets_from = None
    if fractions is not None:
        provenance["fractions"] = splits.fractions_record(fractions)
        subsets_from = {"from": split_files.SUBSETS_FROM_FRACTIONS, "fractions": provenance["fractions"]}
    elif mapping is not None:
        subsets_from = {"from": split_files.SUBSETS_FROM_FOLDS, "mapping": mapping}
    if args.dry_run:
        return _dry_freeze(args, root, filesystem, frame, provenance, subsets_from=subsets_from,
                           then="write and freeze")
    return _freeze(args, root, filesystem, frame, provenance, subsets_from=subsets_from)


def _dry_freeze(args, root, filesystem, frame, provenance, *, subsets_from, matched_sets=None, then: str) -> int:
    """``--dry-run``: every check the real freeze makes, nothing written; a dry run refuses what the run would."""
    from riseup.preprocessing.outcomes import split_files

    done: dict = {}
    try:
        record = split_files.freeze_split(root, args.name, frame, provenance=provenance, filesystem=filesystem,
                                          overwrite=args.overwrite, subsets_from=subsets_from,
                                          matched_sets=matched_sets, dry_run=True, report=done)
    except ValueError as error:
        print(_entry.refusal_words(error), file=sys.stderr)
        return 1
    if done.get("unchanged"):
        print(f"\n--dry-run: split {args.name!r} is already frozen with this assignment ({record['assignment_hash']}), "
              "these folds and these task sets: a run writes nothing.")
    else:
        print(f"\n--dry-run: nothing written. Re-run without it to {then} splits/{args.name}.parquet.")
    return 0


def _freeze(args, root, filesystem, frame, provenance, *, subsets_from, matched_sets=None) -> int:
    """Freeze ``frame`` under ``args.name`` (or say it already is), holding the run marker."""
    from riseup.preprocessing.io import run_marker
    from riseup.preprocessing.outcomes import split_files

    # Every check the real freeze makes, first: what would be refused is refused before the marker is taken.
    split_files.freeze_split(root, args.name, frame, provenance=provenance, filesystem=filesystem,
                             overwrite=args.overwrite, subsets_from=subsets_from, matched_sets=matched_sets,
                             dry_run=True)
    done: dict = {}
    with run_marker.hold(root, command=_entry.command_line("split"), filesystem=filesystem,
                         writes=run_marker.parts(splits=[args.name])):
        record = split_files.freeze_split(root, args.name, frame, provenance=provenance, filesystem=filesystem,
                                          overwrite=args.overwrite, subsets_from=subsets_from,
                                          matched_sets=matched_sets, report=done)
    if not done["written"]:
        print(f"\nsplit {args.name!r} is already frozen with this assignment ({record['assignment_hash']}), these "
              "folds and these task sets: nothing written")
    else:
        print(f"\nsplit {args.name!r}: assignment {record['assignment_hash']}, folds "
              f"{record.get(split_files.FOLD_RECORD_KEY)}"
              + (f", task sets {record[split_files.SUBSET_RECORD_KEY]}"
                 if record.get(split_files.SUBSET_RECORD_KEY) else "")
              + (f", matched sets {record[split_files.MATCHING_RECORD_KEY]}"
                 if record.get(split_files.MATCHING_RECORD_KEY) else ""))
        print(f"record         : splits/{split_files.frozen_record_file(args.name)}")
    _entry.report(split=args.name, assignment_hash=record["assignment_hash"],
                  fold_assignment_hash=record.get(split_files.FOLD_RECORD_KEY),
                  subset_assignment_hash=record.get(split_files.SUBSET_RECORD_KEY))
    return 0


def _read_table(path: str):
    """A supplied file (tsv, csv or parquet), identifiers and parts read as text.

    A tsv or csv is read by the participants file's rule
    (``tables/participants.read_text_table``): only ``n/a`` and an empty cell
    are missing, so ``NA`` or ``None`` is a value, checked as any other.
    """
    import pathlib

    import pandas as pd

    from riseup.preprocessing.outcomes import splits
    from riseup.preprocessing.tables import participants as participants_table

    suffix = pathlib.Path(path).suffix.lower()
    text = ("participant_id", splits.PRETRAIN_SET_COLUMN, splits.TASK_SET_COLUMN, "role", "task", "labelling",
            "case_state")
    if suffix == ".parquet":
        return pd.read_parquet(path)
    if suffix in (".tsv", ".csv"):
        frame = participants_table.read_text_table(path, suffix[1:], text_columns=text)
        return frame.astype({column: "string" for column in text if column in frame.columns})
    raise ValueError(f"{path}: a supplied file is .tsv, .csv or .parquet")


def supply(args: argparse.Namespace) -> int:
    """``--from-file``: freeze a split a study supplies, with its matched sets when given (the notes at the top of this module)."""
    import hashlib
    import pathlib

    import pandas as pd

    from riseup.preprocessing import schema
    from riseup.preprocessing.io import budget, workbench
    from riseup.preprocessing.outcomes import split_files, splits

    try:
        root, filesystem = workbench.resolve_data_root(args.data_root)
    except Exception as error:  # noqa: BLE001 -- the message is the product
        print(f"could not resolve the dataset folder: {error}", file=sys.stderr)
        return 2
    _refuse_if_held(root, args.name, filesystem)
    byte_budget = budget.budget_from_args(args)
    count = _count
    source = pathlib.Path(args.from_file)
    try:
        # Each file priced from its size before it is read (io/budget: the price is not the read).
        message = budget.refusal(source.stat().st_size, force=args.force_full_read, budget=byte_budget, root=root,
                                 hint="a split file is one row per participant")
        if message is not None:
            print(message, file=sys.stderr)
            return 2
        payload = source.read_bytes()
        frame = _read_table(str(source))
        matched = sets_payload = None
        if args.matched_sets is not None:
            sets_source = pathlib.Path(args.matched_sets)
            message = budget.refusal(sets_source.stat().st_size, force=args.force_full_read, budget=byte_budget,
                                     root=root, hint="a matched-sets file is a few rows per case")
            if message is not None:
                print(message, file=sys.stderr)
                return 2
            sets_payload = sets_source.read_bytes()
            matched = _read_table(args.matched_sets)
        ids = store_participants(root, filesystem=filesystem, byte_budget=byte_budget,
                                 force_full_read=args.force_full_read)
    except (OSError, ValueError) as error:
        print(_entry.refusal_words(error), file=sys.stderr)
        return 2
    try:  # a file in names RISE UP does not read is refused with their map before anything else is said of it
        split_files.refuse_old_names(frame, source.name)
    except ValueError as error:
        print(_entry.refusal_words(error), file=sys.stderr)
        return 1
    if "participant_id" not in frame.columns:
        print(f"REFUSED: {source.name} lacks the column(s) ['participant_id']: a supplied split has one row per "
              "participant, named in participant_id", file=sys.stderr)
        return 1
    # A file without the column holds everyone it lists out of pre-training (the gate adds it so): said, never silent.
    pretrain_set_given = splits.PRETRAIN_SET_COLUMN in frame.columns
    try:  # the split's gate, naming the user's file rather than the one it would be written to
        frame = split_files.check_split_frame(frame, where=source.name)
    except ValueError as error:
        print(_entry.refusal_words(error), file=sys.stderr)
        return 1
    listed = set(frame["participant_id"].astype(str))
    outside = sorted(set(ids) - listed)
    beyond = sorted(listed - set(ids))
    if outside and not args.outside_split:
        print(f"REFUSED: {count(len(outside))} participant(s) of the store are not in {source.name}: a split lists "
              f"everyone it is drawn over. Pass --outside-split to write them in no set (an empty "
              f"{splits.PRETRAIN_SET_COLUMN}), or add "
              "them to the file", file=sys.stderr)
        return 1
    if outside:
        rows = pd.DataFrame({"participant_id": pd.array(outside, dtype=schema.ID_DTYPE),
                             splits.PRETRAIN_SET_COLUMN: pd.array([pd.NA] * len(outside), dtype=schema.ID_DTYPE)})
        frame = pd.concat([frame, rows], ignore_index=True)
    frame = frame.sort_values("participant_id", kind="stable").reset_index(drop=True)
    print(f"dataset folder : {root}")
    print(f"supplied       : {source.name}, {count(len(listed))} participant(s) listed"
          + (f"; {count(len(beyond))} not in the store (kept, read by no task)" if beyond else ""))
    if not pretrain_set_given:
        print(f"{splits.PRETRAIN_SET_COLUMN:<15}: not in {source.name}, so everyone it lists is held out from "
              "pre-training")
    if outside:
        print(f"outside        : {count(len(outside))} store participant(s) the file does not list, written in no set "
              "(--outside-split)")
    for name in splits.PRETRAIN_SETS:
        print(f"  {name:<17}: {count(int(splits.in_set(frame, name).sum()))}")
    if splits.TASK_FOLD_COLUMN in frame.columns:
        folds = frame[splits.TASK_FOLD_COLUMN].dropna().astype(int).value_counts().sort_index()
        print("outer folds    : " + ", ".join(f"fold {int(k)}: {count(int(n))}" for k, n in folds.items()))
    if splits.TASK_SET_COLUMN in frame.columns:
        held = frame[splits.TASK_SET_COLUMN].dropna().value_counts()
        print("task sets      : " + ", ".join(f"{k}: {count(int(held.get(k, 0)))}" for k in splits.TASK_SETS)
              + " (supplied)")
    if matched is not None:
        n_sets = int(matched["set_id"].nunique()) if "set_id" in matched else 0
        print(f"matched sets   : {args.matched_sets}, {count(n_sets)} set(s) (supplied)")
    warned: list[str] = []
    warned_facts: list[dict] = []
    if beyond:
        held_out_beyond = frame.loc[frame["participant_id"].astype(str).isin(beyond)
                                    & splits.in_set(frame, splits.PRETRAIN_HELD_OUT)]
        places = [_PLACE_WORDS[name] for column, name in ((splits.TASK_FOLD_COLUMN, "parts"),
                                                          (splits.TASK_SET_COLUMN, "subsets")) if column in frame.columns]
        if len(held_out_beyond):
            words = (f"{count(len(held_out_beyond))} held-out participant(s) of the file are not in this dataset, so "
                     "no analysis here scores them")
            if places:
                one = " or ".join(place.removesuffix("s") for place in places)
                words += (f"; they count in the {' and '.join(places)} shown, so a {one} may hold fewer people here "
                          "than it shows (an analysis refuses one that misses a class)")
            warned.append(words)
            warned_facts.append({"text": words, "kind": "not_in_dataset", "size": len(held_out_beyond),
                                 "places": [name for column, name in ((splits.TASK_FOLD_COLUMN, "parts"),
                                                                      (splits.TASK_SET_COLUMN, "subsets"))
                                            if column in frame.columns]})
        for words in warned:
            print(f"  warning: {words}")
    # Exact, as the printout: the outcome record stays on this machine, and the dashboard shows it.
    held_out = frame.loc[splits.in_set(frame, splits.PRETRAIN_HELD_OUT)]
    _entry.report(
        split=args.name, dry_run=bool(args.dry_run), n_participants=len(frame), n_listed=len(listed),
        n_outside_split=len(outside), n_not_in_store=len(beyond),
        sets={name: int(splits.in_set(frame, name).sum()) for name in splits.PRETRAIN_SETS},
        parts=({} if splits.TASK_FOLD_COLUMN not in frame.columns else
               {str(int(k)): int(n) for k, n in held_out[splits.TASK_FOLD_COLUMN].dropna().astype(int).value_counts()
                .sort_index().items()}),
        subsets=({} if splits.TASK_SET_COLUMN not in frame.columns else
                 {name: int((held_out[splits.TASK_SET_COLUMN] == name).sum()) for name in splits.TASK_SETS}),
        warnings=warned, warning_facts=warned_facts)
    provenance = {"strategy": "supplied", "source": source.name,
                  "source_sha256": hashlib.sha256(payload).hexdigest(),
                  "n_outside_split": len(outside), "n_not_in_store": len(beyond)}
    if sets_payload is not None:
        provenance["matched_sets_source"] = pathlib.Path(args.matched_sets).name
        provenance["matched_sets_sha256"] = hashlib.sha256(sets_payload).hexdigest()
    if args.dry_run:
        return _dry_freeze(args, root, filesystem, frame, provenance, subsets_from=None, matched_sets=matched,
                           then="freeze")
    try:
        return _freeze(args, root, filesystem, frame, provenance, subsets_from=None, matched_sets=matched)
    except ValueError as error:
        print(_entry.refusal_words(error), file=sys.stderr)
        return 1


def run(args: argparse.Namespace) -> int:
    missing = _entry.refuse_missing_folder(args.data_root)
    if missing is not None:
        return missing
    if args.add_subsets is not None:
        return add_subsets(args)
    if args.from_file is not None:
        return supply(args)
    try:
        return draw(args)
    except ValueError as error:  # freeze_split's refusals
        print(_entry.refusal_words(error), file=sys.stderr)
        return 1


#: The draw's settings that take a default recorded when a run gives none; ``fold_rule``
#: only when the draw has parts. *K* (``--n-folds``) and ``--fractions`` have none.
DRAW_DEFAULTS: dict[str, object] = {"pretrain_held_out_fraction": 1.0, "pretrain_select_fraction": 0.0, "seed": 0,
                                   "fold_rule": "dealt"}


def build_parser() -> argparse.ArgumentParser:
    """The runner's command line, one definition."""
    from riseup.preprocessing.io import budget
    from riseup.preprocessing.outcomes import splits

    parser = argparse.ArgumentParser(description=_entry.help_description(__doc__, "split"),
                                     formatter_class=_entry.CommandHelpFormatter)
    parser.add_argument("--data-root", required=True, type=_entry.dataset_root,
                        help="The dataset folder: a local path or a gs:// address.")
    parser.add_argument("--name", required=True, metavar="NAME",
                        help="The split's name: it is written as splits/NAME.parquet.")
    draw_group = parser.add_argument_group(
        "drawing a split", "Give --n-folds, --fractions or both. Every setting used is recorded with\n"
                           "the split, the defaults included.")
    draw_group.add_argument("--pretrain-held-out-fraction", type=float, default=None, metavar="F",
                            help="The share of all participants held out from pre-training, above 0 and at most 1: "
                                 "the people the folds and the analysis's sets are made of "
                                 f"(default: {DRAW_DEFAULTS['pretrain_held_out_fraction']:g}, everyone, so nobody is "
                                 "kept for pre-training a model).")
    draw_group.add_argument("--pretrain-select-fraction", type=float, default=None, metavar="F",
                            help="The share of all participants in pre-training's model-selection set, at least 0 "
                                 "and below 1; the rest is pre-training's training set "
                                 f"(default: {DRAW_DEFAULTS['pretrain_select_fraction']:g}).")
    draw_group.add_argument("--n-folds", type=int, default=None, metavar="K",
                            help="Deal the people held out from pre-training into K folds, at least 2. A draw that "
                                 "leaves a category of --stratify-labelling out of a fold is refused when K people "
                                 "or more hold it, and only warned about when fewer do.")
    draw_group.add_argument("--fractions", default=None, metavar="FRACTIONS",
                            help="Draw one training, one model-selection and one evaluation set from the people held "
                                 "out from pre-training, balanced as asked: fit=a,select=b,evaluate=c, each above 0, "
                                 "summing to 1 (decimals, or ratios such as 1/3). Alone, the split has no folds; with "
                                 "--n-folds it has both, and the sets do not follow the folds.")
    draw_group.add_argument("--seed", type=int, default=None,
                            help="The whole number that fixes the draw: the folds use the seed plus 1, and the sets "
                                 f"from fractions the seed plus 2 (default: {DRAW_DEFAULTS['seed']}).")
    draw_group.add_argument("--fold-rule", choices=list(splits.FOLD_RULES), default=None,
                            help="With --n-folds. dealt: folds within one person of each other in size, and "
                                 "balanced. hash: each person's fold from a number of their own, kept as people are "
                                 f"added (default: {DRAW_DEFAULTS['fold_rule']}).")
    draw_group.add_argument("--stratify-labelling", default=None, metavar="L",
                            help="Balance on the categories each person holds in labels/L.parquet. The first thing "
                                 "balanced on (this one, then each --stratify-column in order) is held within one "
                                 "person per fold, a later one only roughly: in a small study, balance on at most one "
                                 "column beside a label file.")
    draw_group.add_argument("--stratify-column", action="append", default=[], metavar="C[:BINS]",
                            help="Balance on a column of the participants file with one value per person: categories "
                                 "as they are, when participants.json lists them under Levels, and numbers in bins, "
                                 "C:q3 for three of about equal size or C:1960,1975,1990 for cut points. Give it "
                                 "again for more columns.")
    draw_group.add_argument("--missing", action="append", default=[], metavar="C=POLICY",
                            help="What a missing value of the balancing column C does: refuse stops the draw, stratum "
                                 "makes a group of its own, exclude leaves the person out of the split (default: "
                                 f"{splits.DEFAULT_MISSING_POLICY}).")
    draw_group.add_argument("--no-subsets", action="store_true",
                            help="Without --fractions: make no training, model-selection and evaluation sets. By "
                                 "default, from 3 folds up, they are made of whole folds.")
    supplied = parser.add_argument_group("a supplied split")
    supplied.add_argument("--from-file", default=None, metavar="PATH",
                          help="Freeze this tsv, csv or parquet file instead of drawing. It holds participant_id, "
                               "and optionally pretrain_set, task_fold and task_set; without pretrain_set, everyone "
                               "it lists is held out from pre-training.")
    supplied.add_argument("--outside-split", action="store_true",
                          help="With --from-file: write the participants of the canonical tables that the file does "
                               "not list in no set. Without it they are a reason to refuse.")
    supplied.add_argument("--matched-sets", default=None, metavar="PATH",
                          help="With --from-file: the study's matched sets, frozen with the split.")
    parser.add_argument("--add-subsets", nargs="?", const="", default=None, metavar="MAPPING",
                        help="Instead of drawing: give the frozen split NAME its training, model-selection and "
                             "evaluation sets, made of its folds, such as fit=2-4,select=1,evaluate=0. Without a "
                             "mapping, fold 0 evaluates, fold 1 selects and the rest train.")
    parser.add_argument("--overwrite", action="store_true",
                        help="Replace a split frozen under this name; its previous record is kept.")
    parser.add_argument("--dry-run", action="store_true",
                        help="Draw or check the split as a real run does, print every count, and write nothing.")
    budget.add_budget_arguments(parser)
    return parser


#: The settings of a draw, each refused by the other two ways in.
DRAW_SETTINGS: tuple[str, ...] = (*DRAW_DEFAULTS, "n_folds", "fractions")


def get_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse ``argv``: a draw names its parts, its fractions or both, and takes its other defaults (recorded);
    the other two ways in take none of its settings."""
    from riseup.preprocessing.outcomes import splits

    parser = build_parser()
    args = parser.parse_args(argv)
    flags = {name: "--" + name.replace("_", "-") for name in DRAW_SETTINGS}
    balancing = [flag for flag, given in (("--stratify-labelling", args.stratify_labelling is not None),
                                          ("--stratify-column", bool(args.stratify_column)),
                                          ("--missing", bool(args.missing)), ("--no-subsets", args.no_subsets))
                 if given]
    given = [flag for name, flag in flags.items() if getattr(args, name) is not None] + balancing
    supplied = [flag for flag, on in (("--outside-split", args.outside_split),
                                      ("--matched-sets", args.matched_sets is not None)) if on]
    if args.add_subsets is not None:
        if given or supplied or args.from_file is not None:
            parser.error(f"--add-subsets makes task sets from a frozen split's folds and draws nothing; it takes "
                         f"no {', '.join(given + supplied + (['--from-file'] if args.from_file else []))}")
    elif args.from_file is not None:
        if given:
            parser.error(f"--from-file freezes the split as the file gives it; it takes no {', '.join(given)}")
    else:
        if supplied:
            parser.error(f"{', '.join(supplied)} go with --from-file")
    args.defaults = []
    if args.add_subsets is None and args.from_file is None:
        if args.n_folds is None and args.fractions is None:
            parser.error("a draw names its parts (--n-folds K, at least 2), the fractions its task sets are drawn "
                         "from (--fractions fit=a,select=b,evaluate=c), or both: K has no default")
        if args.n_folds is not None and args.n_folds < 2:
            parser.error(f"--n-folds {args.n_folds}: K parts are at least 2")
        if args.n_folds is None and args.fold_rule is not None:
            parser.error("--fold-rule deals parts: it goes with --n-folds")
        if args.fractions is not None:
            if args.no_subsets:
                parser.error("--fractions draws the task sets; --no-subsets asks for none")
            try:
                args.fractions = splits.parse_fractions(args.fractions)
            except ValueError as error:
                parser.error(f"--fractions: {error}")
        for name, value in DRAW_DEFAULTS.items():
            if name == "fold_rule" and args.n_folds is None:
                continue  # no parts to deal
            if getattr(args, name) is None:
                setattr(args, name, value)
                args.defaults.append(name)
        if args.fractions is None and not args.no_subsets and args.n_folds >= 3:
            args.defaults.append("subsets")
    try:
        columns = [splits.parse_balance_column(text)[0] for text in args.stratify_column]
    except ValueError as error:
        parser.error(str(error))
    policies: dict[str, str] = {}
    for text in args.missing:
        column, sep, policy = text.partition("=")
        if not sep or policy not in splits.MISSING_POLICIES:
            parser.error(f"--missing {text!r}: write C=POLICY, the policy one of {list(splits.MISSING_POLICIES)}")
        if column not in columns:
            parser.error(f"--missing {text!r}: {column!r} is not a --stratify-column")
        policies[column] = policy
    args.missing = policies
    return args


def main(argv: list[str] | None = None) -> int:
    """Console entry point: parse ``argv`` and run. Returns the exit code."""
    return _entry.run_main("split", run, get_args, argv)


if __name__ == "__main__":
    raise SystemExit(main())
