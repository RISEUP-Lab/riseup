"""Build a canonical store from a raw-sensor cohort, one batch of participants at a time.

The writing half every raw-sensor runner shares (``riseup.run.axivity``,
``riseup.run.e4``, ``riseup.run.eplus``). A runner owns what differs
between cohorts -- discovery, reconciliation, its flags -- and hands this module two
callables; everything from "process a participant" to "the store is finished" is
defined once, here, so a rule fixed in it is fixed for every cohort.

    plan_shards -> for each pending batch:
        process(participant) -> sweep(subject)?                 the runner's computation
        -> QC summaries -> feature shard? -> canonical shards   all or nothing per batch
    -> finalize every table, then coalesce every one -> finalize the feature store?

A refusal and a crash are different answers
-------------------------------------------
``provenance.ParticipantRefused`` is an adapter declining a participant **by design**
-- every deployment refused for a recorded reason, a local hour that repeats. It is
the same answer on every run, so it is **recorded and does not block completion**:
the participant is absent from the store, and :class:`BatchRunResult` says who and
why in this run. The build record keeps every participant the build refused, in
any of its runs (``canonical.record_refusals``): each batch's members are set in
it before the batch's shards are written, as its quality records are, so a
refusal survives a run stopped afterwards, a batch written is never met again,
and a participant refused in a batch that never landed and built by the resume
leaves the list. The participants built without a sensor they were asked for,
in some or every one of their sessions, are kept beside them by the same rule
(``canonical.record_without_sensors``), read from the batch's quality records
(``qc_summary.sensors_lacking``), and :func:`print_result` names them.

Any other exception is a **crash**. A batch with a crashed member writes
**nothing** -- no quality record, no feature shard, no canonical shard -- because a shard is
every one of its participants or none: written without the crashed one, it would be
indistinguishable from a batch whose member was legitimately absent. The plan still
names the batch, so it stays pending, nothing is finalized, and a re-run without
``overwrite`` redoes exactly those batches. The other members of a crashed batch are
still processed, so one run surfaces every crash rather than one per retry; their
rows are recomputed on the retry. ``riseup.run.windowing`` applies the same rule
to the feature store.

Running out of memory is neither. A ``MemoryError`` while one participant is
processed is the computer's, not the recording's: the next participant would most
likely meet it too. So the run ends there, with that participant's batch
unwritten and pending as after a crash, raising :class:`ParticipantOutOfMemory`,
which the runner says plainly (``run._entry.run_main``: exit 6). The same command
resumes at that batch.

A store that holds nobody is not finished. When every participant was refused, in
this run and in the runs it resumes, the store is left unfinalized (exit 1): a batch
written before this run counts as holding someone only when a member has a
per-participant quality record, which is written for every participant whose rows reach
the store, before the batch's shards.

The end of a run finalizes every table, then coalesces every one, so a run killed
during the coalesce leaves every table complete and resumes by coalescing the
rest, recomputing no batch (:func:`pending_batches`).

A resume writes the batches its build started with
--------------------------------------------------
A batch is pending when its shards are absent, and the plan says which
participants each batch holds. So a resume whose plan cuts the participants
otherwise (another batch size) or names others would count a batch as written
that holds other people, and could finish the store without a participant who
failed. Each shard directory's index (``canonical._sync_shard_index``, written
before its first shard) holds the plan the build started with, so a resume
compares its plan with every index already in the store, and one that differs
is refused before any participant is processed (:func:`plan_differences`;
``BuildSettingsMismatch``, exit 1 from a runner). ``workers`` may differ. A
store without a shard directory has nothing to compare.

An unfinished build that holds nobody (:func:`holds_nobody`: no table file and no
quality record, so every batch it wrote, if any, held only participants it refused) has
nothing a new build could be mixed with. So a run over it starts a new build, with
its own settings and its own plan, rather than resuming it: the empty batches are
removed first, as ``overwrite`` removes them, and every batch is processed. A retry
with other options after every participant failed, or after every participant was
refused (``--wear-method detach`` on recordings without temperature), is neither
refused for its settings nor for its participants. This is the batched writer's
rule; ``canonical.start_build`` is unchanged.

``overwrite`` starts clean
--------------------------
A rebuild first removes every canonical table a previous run left, in both forms
-- its shard directories and its coalesced single files, at every resolution
(``canonical.discard_for_rebuild``, which a vendor runner calls too) -- and, with a
sweep, the feature configuration directory, and every per-participant quality record
under ``wearables/qc/``. Otherwise a batch that crashes this time would
leave last time's shard in place for a later resume to count as done, a
participant this run refuses would keep last time's quality record beside tables that no
longer describe them, and a rebuild that crashes before marking a table would leave
the previous build's single file reading as complete. So a rebuild killed or crashed
while writing shards leaves a store that reads as absent or unfinished, never as the
previous build; one killed after a marker reads the new build; and re-running without
``overwrite`` resumes it.

Several cores
-------------
``workers`` greater than one computes participants in that many worker processes
(:func:`_pool_outcomes`) and changes nothing else. Only the computation moves: each
worker runs ``process`` and ``sweep`` for one participant and hands the result back,
and this process takes the results **in plan order**, prints them, and writes every
quality record and shard itself, batch by batch, exactly as with one. So the files are the
same bytes whatever the count, and resume, refusals and crashes keep the rules above.
``process`` and ``sweep`` must then be picklable (a module-level function, or a
``functools.partial`` of one); they are sent once to each worker, not once per
participant. A worker that dies (most often the computer running out of memory) ends
the run; what was written is kept, and a re-run with fewer workers resumes it. A stop
ends the workers at once rather than waiting for the participants they hold.

Local roots only, as the three runners are.
"""

from __future__ import annotations

import concurrent.futures
import contextlib
import itertools
import json
import signal
import sys
import time
import typing as t
import warnings
from collections.abc import Callable, Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from tqdm.auto import tqdm

from riseup.preprocessing import build_cost, schema
from riseup.preprocessing.build_settings import BuildSettings, BuildSettingsMismatch
from riseup.preprocessing.io import canonical, paths, processes, qc_summary, run_marker
from riseup.preprocessing.io import features as features_io
from riseup.preprocessing.provenance import ParticipantRefused
from riseup.preprocessing.sensors.accelerometer import axis_checks
from riseup.preprocessing.tables import epochs as epoch_table
from riseup.preprocessing.tables import participants as participants_table

#: The declared shape of each table a batch may write, canonical or derived, for a
#: batch that produced no rows.
_EMPTY_TABLE: dict[str, tuple[list[str], dict[str, str]]] = {
    "epochs": (schema.EPOCH_COLUMNS, schema.EPOCH_DTYPES),
    "intervals": (schema.SLEEP_EPISODE_COLUMNS, schema.SLEEP_EPISODE_DTYPES),
    "daily": (schema.DAILY_COLUMNS, schema.DAILY_DTYPES),
    "sessions": (schema.SESSIONS_COLUMNS, schema.SESSIONS_DTYPES),
    "windowed_features": (schema.WINDOWED_FEATURE_COLUMNS, schema.WINDOWED_FEATURE_DTYPES),
    "window_qc": (schema.WINDOW_QC_COLUMNS, schema.WINDOW_QC_DTYPES),
}


@dataclass(frozen=True)
class BatchRunResult:
    """What :func:`run_batches` did.

    Attributes
    ----------
    n_written : int
        Participants whose rows reached the store in this run.
    refused : tuple of (participant_id, reason)
        Declined by the adapter by design in this run; absent from the store, not retried. The build record keeps
        those of every run of the build (``canonical.recorded_refusals``).
    failed : tuple of (participant_id, message)
        Crashed; their batches were not written and stay pending.
    n_batches, n_batches_already_done, n_batches_pending : int
        The plan's batch count, those written before this run, and those still
        unwritten after it.
    complete : bool
        Every canonical table was finalized and coalesced.
    written : tuple of (label, path)
        The coalesced files, labelled ``epochs@60s``, ``intervals``, ``daily``.
    feature_dir : Path or None
        The feature configuration directory, when a sweep ran.
    feature_store_complete : bool or None
        Whether the feature store was marked complete; ``None`` when no sweep ran.
    notes : tuple of str
        What the summary says of the tables this run wrote, a sentence each and once a run
        (:func:`not_aggregated_note`).
    """

    n_written: int
    refused: tuple[tuple[str, str], ...]
    failed: tuple[tuple[str, str], ...]
    n_batches: int
    n_batches_already_done: int
    n_batches_pending: int
    complete: bool
    written: tuple[tuple[str, Path], ...]
    feature_dir: Path | None
    feature_store_complete: bool | None
    notes: tuple[str, ...] = ()

    @property
    def exit_code(self) -> int:
        """``0`` when the store was finished, refusals included; ``1`` otherwise."""
        return 0 if self.complete else 1


def batch_frame(frames: list[pd.DataFrame], table: str) -> pd.DataFrame:
    """One batch's frames concatenated, or the declared empty table when there are none.

    A batch whose every member was refused is still written: a shard the plan names
    but that has no file makes ``canonical.finalize_canonical_table`` refuse for
    ever, and "nobody in this batch produced a row" is a fact to record rather than
    a gap to leave.

    Parameters
    ----------
    frames : list of pandas.DataFrame
        The batch's per-participant frames for ``table``.
    table : str
        A canonical or feature table name.

    Returns
    -------
    pandas.DataFrame
    """
    if frames:
        return pd.concat(frames, ignore_index=True)
    columns, dtypes = _EMPTY_TABLE[table]
    return pd.DataFrame(columns=columns).astype(dtypes)


#: The epoch resolutions a run writes: the extracted one, then the aggregate if any (``canonical.epoch_resolutions``).
epoch_resolutions = canonical.epoch_resolutions


def _tables(resolutions: list[int], optional_tables: tuple[str, ...] = ()):
    """Every ``(table, epoch_length_s)`` a run writes, ``None`` for the tables with no resolution.

    The canonical tables every build writes, then the optional ones this run's
    pathway writes (``canonical.OPTIONAL_TABLES``; ``sessions`` for a pathway
    whose sessions are deployments cut from the data).
    """
    return canonical.table_resolutions(resolutions, (*canonical.CANONICAL_TABLES, *optional_tables))


def _check_optional(optional_tables: tuple[str, ...]) -> tuple[str, ...]:
    """Refuse a name that is not one of ``canonical.OPTIONAL_TABLES`` (``canonical.written_tables``)."""
    return canonical.written_tables(optional_tables)[len(canonical.CANONICAL_TABLES):]


def pending_batches(root: Path, plan: pd.DataFrame, resolutions: list[int],
                    optional_tables: tuple[str, ...] = ()) -> set[int]:
    """Batches still to write, unioned across every table and resolution.

    The union: a run killed between writing ``epochs`` and ``daily`` for one batch
    has it present in one table and absent from the other, and only redoing it
    satisfies both.

    A derived table (``canonical.DERIVED_TABLES``) never makes a batch pending: a
    missing coverage shard beside a present epochs shard -- a store begun before
    the table existed -- is derived from the stored epochs before finalizing, not
    recomputed from the recordings.

    None is pending once every table the run writes is complete and one is
    still in shards (:func:`_coalesce_interrupted`): a run killed while
    coalescing, whose coalesced tables have no shard directory left to count.
    """
    tables = list(_tables(resolutions, _check_optional(optional_tables)))
    if _coalesce_interrupted(root, tables):
        return set()
    pending: set[int] = set()
    for table, length in tables:
        if table in canonical.DERIVED_TABLES:
            continue
        pending |= canonical.pending_canonical_shards(
            root, table, shard_index=plan, epoch_length_s=length
        )
    return pending


def _coalesce_interrupted(root: Path, tables: list[tuple[str, int | None]]) -> bool:
    """Whether a run's finalize pass finished and its coalesce pass did not.

    Every table complete (``canonical.canonical_table_state``) and one still a
    shard directory, which under :func:`run_batches` (every table finalized,
    then every one coalesced) is a run killed between its first coalesce and its
    last: the single files are this build's, and every batch was written. A
    finished store has no shard directory, and an ``overwrite`` rebuild that
    is still writing has unmarked ones, so neither reads as this.
    """
    return all(
        canonical.canonical_table_state(root, table, epoch_length_s=length) == canonical.STATE_COMPLETE
        for table, length in tables
    ) and any(canonical.canonical_shard_dir(root, table, epoch_length_s=length).is_dir() for table, length in tables)


#: The build setting that holds a plan's batch size, as every raw-sensor runner names it (``--batch-size``).
BATCH_SIZE_SETTING: str = "batch_size"

#: How a resume's plan differs from the one its build started with (``canonical.plan_differences``).
plan_differences = canonical.plan_differences


def _refuse_another_plan(root: Path, plan: pd.DataFrame, tables: list[tuple[str, int | None]],
                         settings: BuildSettings | None, subset_options: Sequence[str] = ()) -> None:
    """Refuse a resume whose plan differs from a shard index in the store (:func:`plan_differences`).

    Every table the run writes, at every resolution, whose shard directory
    holds an index: one small file each, and no shard is opened. The way out
    names the runner's own options that choose participants, ``subset_options``.
    """
    batch_size = (settings.settings if settings is not None else {}).get(BATCH_SIZE_SETTING)
    batch_size = batch_size if isinstance(batch_size, int) and not isinstance(batch_size, bool) else None
    for table, length in tables:
        stored = canonical.read_shard_index(root, table, epoch_length_s=length)
        lines = [] if stored is None else plan_differences(stored, plan, batch_size=batch_size)
        if lines:
            raise BuildSettingsMismatch(
                "this dataset folder holds batches written with another batch size or other participants, and a "
                "resume must keep the batches its build started with, or the tables could end as finished "
                "without some participants:\n  - " + "\n  - ".join(lines)
                + "\nResume with the --batch-size and the participants it was started with"
                + (f" (the same {' and '.join(subset_options)})" if subset_options else "")
                + ", or rebuild with --overwrite.")


def _refuse_other_feature_settings(root: Path, feature_slug: str, feature_config: Mapping[str, Any],
                                   settings: BuildSettings | None) -> None:
    """Refuse a resume that would add windows to a feature set computed with other settings
    (``features.resume_differences``), before a participant is processed rather than at the first batch's write.

    A feature set is a folder of its own, so it can differ where the build's settings do not: ``riseup.run.windowing``
    may have written it since. Where the build's settings differ too, ``canonical.start_build`` refuses the resume and
    names every one of them, so this leaves it to say so.
    """
    record = canonical.read_build_record(root)
    if record and not record.get("complete") and canonical.why_resume_refused(record, settings) is not None:
        return
    stored = features_io.read_config(root, feature_slug)
    differences = features_io.resume_differences(stored, feature_config) if stored is not None else {}
    if differences:
        raise BuildSettingsMismatch(
            features_io.other_settings_words(features_io.config_dir(root, feature_slug), differences,
                                             names=settings.names if settings is not None else None)
            + "\nResume with the settings it was started with, or rebuild with --overwrite, which replaces the tables "
              "and this feature set.")


#: Whether the store holds no participant, so that an unfinished build there is started afresh by
#: :func:`run_batches` (``canonical.holds_nobody``).
holds_nobody = canonical.holds_nobody


def holds_a_build(root: Path) -> bool:
    """Whether the dataset folder holds tables a build wrote: a build record, or an ``epochs`` table (a store built
    before build records existed has only that).

    Such a folder's reconciliation file is the count its build made, at that build's settings and with the
    participants it refused, so a run that reads no signal (``--reconcile-only``) writes it only as the build
    would have: what it does is :func:`reconciliation_action`'s.
    """
    if canonical.read_build_record(root) is not None:
        return True
    epochs = Path(canonical.table_dir(root, "epochs"))
    return epochs.is_dir() and any(epochs.iterdir())


def kept_reconciliation(root: Path, path: Path, *, setting: str = "min_session_hours") -> str:
    """What ``--reconcile-only`` says when it leaves a build's reconciliation file as it is (:func:`holds_a_build`).

    Names the build's own ``setting`` (``--min-session-hours``) from its record when it has one, since that is the
    count the file holds, and the way to a file counted at other settings: build the tables again with them.
    """
    value = ((canonical.read_build_record(root) or {}).get("settings") or {}).get(setting)
    at = "" if value is None else f", made at --{setting.replace('_', '-')} {float(value):g}"
    return (f"  {path} was left as it is: this folder holds tables, and the file is their build's count{at}, with the "
            "participants that build refused. A run that reads no signal cannot remake it, so the count above was "
            "printed only. To count at other settings, build the tables again with them and --overwrite.\n"
            "  Nothing was read or written.")


#: What ``--reconcile-only`` does with a dataset folder's reconciliation file (:func:`reconciliation_action`).
RECONCILE_WRITE: str = "write"
RECONCILE_KEEP: str = "keep"
RECONCILE_REMAKE: str = "remake"
RECONCILE_NONE: str = "none"


def reconciliation_action(root: Path, path: Path) -> tuple[str, dict | None]:
    """What ``--reconcile-only`` does with the reconciliation file at ``path``, and the build record's values it is
    made with.

    A build writes the file at the end of each run that gets there: a run that is stopped or runs out of memory
    writes none, and a run in which a participant failed writes one that a later run of the same build replaces. So:

    - a folder that holds no tables (:func:`holds_a_build`): :data:`RECONCILE_WRITE`, the count as the command was
      given it;
    - a finished build's file, or a file beside tables no record describes: :data:`RECONCILE_KEEP`, left as it is
      (:func:`kept_reconciliation`);
    - an unfinished build, whatever file is there, or a finished build that left none: :data:`RECONCILE_REMAKE`,
      made from its build record (:func:`recorded_reconciliation`, returned beside it), as the build would have made
      it now (:func:`remade_reconciliation`);
    - no file, and no record that says the build's settings: :data:`RECONCILE_NONE`, nothing written
      (:func:`unremade_reconciliation`).

    The caller holds the folder's run marker (``io/run_marker.hold``) while it decides and writes: an unfinished
    build may be running.
    """
    if not holds_a_build(root):
        return RECONCILE_WRITE, None
    record = canonical.read_build_record(root)
    recorded = recorded_reconciliation(root)
    if recorded is None or (record.get("complete") is True and path.exists()):
        return (RECONCILE_KEEP, None) if path.exists() else (RECONCILE_NONE, None)
    return RECONCILE_REMAKE, recorded


def recorded_reconciliation(root: Path) -> dict | None:
    """What ``--reconcile-only`` takes from the build record to make the reconciliation file as the build would have.

    The build's own settings: its ``min_session_hours``, its ``min_block_s`` where its command has one (``None``
    otherwise), and the participants it refused so far (``canonical.recorded_refusals``). ``None`` where the record
    does not say the build's ``min_session_hours`` (no record: tables built before records existed), so the file
    cannot be made as the build would have.
    """
    settings = (canonical.read_build_record(root) or {}).get("settings") or {}
    if not isinstance(settings.get("min_session_hours"), (int, float)):
        return None
    return {"min_session_hours": float(settings["min_session_hours"]),
            "min_block_s": settings.get("min_block_s"),
            canonical.PARTICIPANTS_REFUSED: canonical.recorded_refusals(root)}


def remade_reconciliation(path: Path, recorded: dict, *, finished: bool, replaced: bool) -> str:
    """What ``--reconcile-only`` says when it makes the file from the build record (:data:`RECONCILE_REMAKE`).

    ``finished``: whether the build has finished (a finished build that left no file); ``replaced``: whether a file
    was there before, which an earlier run of the unfinished build wrote (a run in which a participant failed), or an
    earlier build (one an ``--overwrite`` replaced).
    """
    at = f"at the build's own --min-session-hours {recorded['min_session_hours']:g}"
    if finished:
        why = (f"this folder holds a finished build's tables and no reconciliation file, so the file was made from "
               f"their build record, {at}, with the participants the build refused.")
    else:
        state = ("the file there was written by an earlier run of it or by an earlier build" if replaced
                 else "a run that is stopped or runs out of memory writes no file")
        why = (f"the build of this folder's tables has not finished, and {state}, so the file was "
               f"{'made again' if replaced else 'made'} from their build record, {at}, with the participants the "
               "build has refused so far. Running the build's command again without --overwrite finishes it and "
               "writes the file anew.")
    return f"  wrote {path}: {why}\n  Nothing else was written."


def unremade_reconciliation(path: Path) -> str:
    """What ``--reconcile-only`` says when a folder holds tables, no reconciliation file and no build record that
    says the settings its file would be made at (:func:`recorded_reconciliation`)."""
    return (f"  {path} was not written: this folder holds tables, and no record of the settings they were built "
            "with, so the file cannot be made as their build would have made it. The count above was printed only. "
            "To have the file, build the tables again with --overwrite.\n"
            "  Nothing was read or written.")


def build_refusals(root: Path, result: BatchRunResult) -> list[dict]:
    """The participants the build refused in all its runs, for a runner's reconciliation file.

    The build record's (``canonical.recorded_refusals``), with this run's ``result.refused`` beside them: a refusal
    in a batch this run left unwritten reaches the record only when a resume writes the batch. Once the build has
    finished, the record's list.
    """
    return canonical.merge_refusals(canonical.recorded_refusals(root), result.refused)


def _held_before(root: Path, plan: pd.DataFrame, done: set[int]) -> bool:
    """Whether a batch written before this run holds anyone: a member with a quality record.

    A batch writes its members' quality records before its shards, and a member it
    refused gets none, so a written batch whose members have no record holds
    nobody (``batch_frame``'s empty tables).
    """
    members = plan.loc[plan["shard_idx"].isin(done), "participant_id"]
    return any(canonical.qc_path(root, str(participant)).exists() for participant in members)


#: What :func:`discard_shards` says before the counts of what it removed, under ``overwrite``.
_OVERWRITE_REMOVED: str = "--overwrite: removed the previous build"

#: What it says when a run starts a new build over an unfinished one that holds nobody (:func:`holds_nobody`).
_NOBODY_REMOVED: str = ("Starting a new build: the unfinished build in this dataset folder holds no participant "
                        "(each one it processed was refused or failed), so this run does not resume it, and its "
                        "settings and participants do not bind this run. Removed what it wrote")


def discard_shards(root: Path, resolutions: list[int], *, feature_slug: str | None,
                   said: str = _OVERWRITE_REMOVED) -> None:
    """Remove what a previous run left, before a rebuild writes.

    The store's own discard (:func:`canonical.discard_for_rebuild`, which a
    vendor runner calls too): every canonical table in both forms, its shard
    directory and its coalesced single file, the optional tables' included, at
    every resolution present, and every per-participant quality record under
    ``wearables/qc/`` (the runners' reconciliation JSONs beside them are kept).
    Then, when ``feature_slug`` is given, that feature configuration directory
    -- ``None`` leaves ``features/`` alone. Says what it removed, so a rebuild
    that then crashes has said where the previous build went: ``said``, then
    the counts.
    """
    removed = canonical.discard_for_rebuild(root, resolutions)
    if removed.single_files or removed.tables or removed.qc_records:
        print(f"{said}: {removed.single_files} table file(s), "
              f"{removed.shard_files} shard file(s) in {removed.tables} shard folder(s), "
              f"{removed.qc_records} quality record(s)")
    if feature_slug is not None:
        paths.remove_tree(features_io.config_dir(root, feature_slug), None)


def format_provenance(provenance: dict) -> str:
    """One line on the time axis, the re-grid and calibration, printed per participant.

    Printed rather than documented once because the time axis is the most important
    caveat on a cohort's timestamps (``reconstructed`` on the Empatica devices).
    """
    parts = [f"time axis {provenance['time_axis']}"]
    resampling = provenance["resampling"]
    if resampling is None:
        parts += ["not resampled", f"{provenance['fs']} Hz"]
    else:
        if resampling["target_hz"] is not None:
            onto = f"a {resampling['target_hz']:g} Hz grid"
        else:
            # Sessions re-gridded at different nominal rates: the subject-level
            # target is None by design, so name each session's grid instead.
            rates = ", ".join(
                f"{s['resampling']['target_hz']:g}" for s in provenance["sessions"]
            )
            onto = f"per-session grids ({rates} Hz)"
        grid = (
            f"resampled {resampling['n_samples_in']:,} -> {resampling['n_samples_out']:,} "
            f"samples onto {onto}"
        )
        if resampling.get("achieved_hz_in") is not None:
            grid += (
                f" (recorded rate {resampling['achieved_hz_in']:.4f} Hz, "
                f"{resampling.get('n_unmatched', 0):,} unmatched ticks)"
            )
        parts.append(grid)
    parts.append(f"{provenance['n_sessions_calibrated']}/{provenance['n_sessions']} calibrated")
    return ", ".join(parts)


#: How a study leaves a recording out where the participants file says what to process.
LEAVE_OUT_ROW: str = "leave its row out of the participants file and build again with --overwrite"


def report_clipped_recordings(result: BatchRunResult, root: Path, *, leave_out: str = LEAVE_OUT_ROW) -> None:
    """Name the store's recordings over the clipped limit (``axis_checks.CLIPPED_SHARE_LIMIT``).

    Printed at the end of a finished build, and **nothing is removed**: leaving a
    recording out is the study's choice. Read from the quality records, so a resumed
    build names the recordings it wrote before it stopped. With none over, it says
    so; with no recording in the records, it says nothing. A record that cannot be
    read is named and left out: the build is finished, and nothing here may fail it.

    Parameters
    ----------
    result : BatchRunResult
        The run's; an unfinished one prints nothing.
    root : Path
        The dataset's root.
    leave_out : str, optional
        How a study leaves a recording out on this pathway, to follow "To leave one
        out, ". Default :data:`LEAVE_OUT_ROW`.
    """
    if not result.complete:
        return
    checked, unread = [], []
    for path in canonical.qc_records(root):
        try:
            record = json.loads(paths.read_text(path, None))
            participant = str(record["participant_id"])
            checked += [(participant, session) for session in axis_checks.clipped_sessions(record)]
        except Exception as exc:  # noqa: BLE001 - whatever is wrong with one record, the build is finished
            unread.append(f"{path}: {type(exc).__name__}")
    if unread:
        print(f"\n{len(unread)} quality record(s) could not be read for the recordings' clipped samples:")
        print("\n".join(f"  {line}" for line in sorted(unread)))
    if not checked:
        return
    over = sorted(((participant, session) for participant, session in checked if session.over),
                  key=lambda named: (named[0], str(named[1].session_id)))
    n_unchecked = sum(session.over is None for _, session in checked)
    print(
        f"\n{len(over)} of {len(checked) - n_unchecked} recording(s) checked have more than "
        f"{axis_checks.CLIPPED_SHARE_LIMIT * 100:g} % of samples with an accelerometer axis at the end of its range, "
        "often the sign of a faulty axis."
    )
    if over:
        print(f"Nothing was removed. To leave one out, {leave_out}.")
    for participant, session in over:
        label = participant if session.session_id is None else f"{participant} {session.session_id}"
        print(f"  {label}: {session.share * 100:.3g} %")
    if n_unchecked:
        print(f"  {n_unchecked} recording(s) could not be checked: the device's range limits are not known.")


def report_participants_file(root: Path) -> None:
    """Report on the root's supplied ``participants`` file, **non-fatally**.

    The fourth canonical table is input, not output: the study supplies it and
    ``labeling.py`` joins from it. A store build does not consume it and a study may
    not have written it yet, so an unusable file warns rather than failing the
    wearable tables beside it.
    """
    issues = participants_table.validate_participants_file(root)
    if not issues:
        print(f"  participants     -> {participants_table.find_participants_file(root)}")
        return
    warnings.warn(
        f"participants file at {root} is not usable as a label source:\n  - "
        + "\n  - ".join(issues)
        + "\nThe canonical wearable tables above are unaffected -- this table is "
        "supplied by the study, not produced here.",
        UserWarning,
        stacklevel=1,
    )


#: One participant's answer, as :func:`_compute` gives it: ``("ok", subject, features or None, seconds)``,
#: ``("refused", reason)``, ``("failed", "Type: message")`` or ``(OUT_OF_MEMORY, what the error said)``.
Outcome = tuple

#: The answer of a participant whose processing ran out of memory: the run ends (:class:`ParticipantOutOfMemory`).
OUT_OF_MEMORY: str = "out_of_memory"


class ParticipantOutOfMemory(MemoryError):
    """The computer ran out of memory while one participant was processed: the run ends, as running out does anywhere.

    Not that participant's failure: the cause is the computer's memory, which the next participant would most likely
    meet too, and a run that carried on would leave the participant's batch pending for a reason no fix of theirs
    removes. So the run stops at once with the batch unwritten, which a resume redoes, and, being a
    ``MemoryError``, it reaches ``run._entry.run_main``, which says it plainly and exits ``EXIT_OUT_OF_MEMORY``.
    """

    def __init__(self, participant: str, detail: str = "") -> None:
        said = f": {detail}" if detail else ""
        super().__init__(f"while {participant} was processed{said}")
        self.participant = participant

#: How long the main process waits on a worker before looking up again, in seconds: short, so a stop request (a
#: signal, or the stop file's watcher on Windows) is acted on promptly while the workers compute.
_WAIT_SLICE_S: float = 0.5

#: Participants submitted to the pool beyond the one being waited on, per worker: enough that no worker waits for
#: work, few enough that results waiting their turn hold little memory.
_AHEAD_PER_WORKER: int = 2


def _compute(process: Callable[[str], dict], sweep: Callable[[dict], dict] | None,
             optional_tables: tuple[str, ...], participant: str) -> Outcome:
    """One participant's computation and its answer: what the loop in :func:`run_batches` acts on.

    The exceptions are turned into words here, so the answer crosses a process boundary whatever raised; a
    refusal's words and a crash's are the ones :func:`run_batches` records, and running out of memory
    (:data:`OUT_OF_MEMORY`) ends the run there, in this process or a worker's alike.
    """
    started = time.time()
    try:
        with warnings.catch_warnings():
            # The default settings cause it, for every participant: the run says it once (not_aggregated_note).
            warnings.simplefilter("ignore", epoch_table.NotAggregatedWarning)
            subject = process(participant)
        lacking = [name for name in optional_tables if name not in subject]
        if lacking:
            # A crash, not a refusal: the pathway owes these tables for every participant.
            raise KeyError(f"the subject carries no {lacking} table, which this run writes")
        features = sweep(subject) if sweep is not None else None
    except ParticipantRefused as exc:
        return ("refused", str(exc))
    except MemoryError as exc:
        if isinstance(exc, processes.MemoryCeiling):  # a ceiling the run was given: this participant's crash
            return ("failed", f"{type(exc).__name__}: {exc}")
        return (OUT_OF_MEMORY, str(exc))
    except Exception as exc:  # noqa: BLE001 -- one bad recording must not cost the run
        return ("failed", f"{type(exc).__name__}: {exc}")
    return ("ok", subject, features, time.time() - started)


def not_aggregated_note(columns: t.Iterable[str], epoch_length_s: int, aggregate_to: int) -> str | None:
    """The summary's sentence on the ``columns`` (``schema.NON_AGGREGABLE_SIGNALS``) that hold values in the epochs a
    build wrote and none in the longer epochs it averaged them to; ``None`` when there are none. **Pure.**

    A build says it once: ``tables/epochs.aggregate_epochs`` warns at each call, which would be once for each
    participant, of something the default settings cause and nobody need act on.
    """
    columns = sorted(columns)
    if not columns:
        return None
    return (f"{' and '.join(columns)} is not carried to the {aggregate_to} s epochs, where it is empty: it measures "
            f"the variation within each {epoch_length_s} s epoch, and an average of those is not the variation within "
            "a longer one.")


def recorded_rates(root: Path) -> dict[str, dict[str, list[float]]]:
    """The sampling rates a finished raw-sensor build records, by build record key: ``sampling_rates_hz``
    (``qc_summary.sampling_rates``) and ``device_sampling_rates_hz`` (``qc_summary.device_sampling_rates``).

    Read from every quality record of the store at ``root``, those a resumed build wrote before it stopped
    included, as ``canonical.finish_build``'s keywords: :func:`run_batches` passes them at the build's end, and a
    raw-sensor runner closing the record of a build that wrote every table passes them too
    (``run._entry.close_written_build``). A record that cannot be read is left out, as
    :func:`report_clipped_recordings` leaves it, which names it: the build is finished, and nothing here may fail
    it. Local roots only, as the raw-sensor runners are.
    """
    records = []
    for path in canonical.qc_records(root):
        try:
            records.append(json.loads(paths.read_text(path, None)))
        except Exception:  # noqa: BLE001, S112 - whatever is wrong with one record, the build is finished
            continue
    return {"sampling_rates_hz": qc_summary.sampling_rates(records),
            "device_sampling_rates_hz": qc_summary.device_sampling_rates(records)}


#: A worker's run: ``process``, ``sweep`` and the optional tables, installed once per worker by :func:`_install`.
_installed: dict[str, t.Any] = {}


def _install(process: Callable[[str], dict], sweep: Callable[[dict], dict] | None,
             optional_tables: tuple[str, ...]) -> None:
    """A worker's initializer: keep the run's computation, ignore Ctrl-C, and use one thread for numerical work.

    Ctrl-C is the main process's to act on (it ends the workers). One thread each, where ``threadpoolctl`` is
    installed, so N workers keep N cores busy rather than N times the cores' threads competing.
    """
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        from threadpoolctl import threadpool_limits
    except ImportError:
        pass
    else:
        _installed["limits"] = threadpool_limits(limits=1)
    _installed.update(process=process, sweep=sweep, optional_tables=optional_tables)


def _compute_installed(participant: str) -> Outcome:
    """:func:`_compute` with what :func:`_install` kept: the task a worker runs."""
    return _compute(_installed["process"], _installed["sweep"], _installed["optional_tables"], participant)


class WorkerDied(MemoryError):
    """A worker process ended without answering, most often because the computer ran out of memory.

    A ``MemoryError``, so a runner's ``run._entry.run_main`` says it as running out of memory (one plain sentence
    and ``EXIT_OUT_OF_MEMORY``), never as a traceback.
    """


@contextlib.contextmanager
def _worker_died_on_broken_pool() -> Iterator[None]:
    """Turn the pool's ``BrokenProcessPool`` into :class:`WorkerDied`, wherever the pool says it.

    A worker that dies breaks the whole pool, and the pool says so at the next contact: reading the answer of a
    participant that was computing, or handing it the next participant when the one that died was idle. Both are
    the same event, so both end the run with the same sentence.
    """
    try:
        yield
    except concurrent.futures.process.BrokenProcessPool as exc:
        # What to do next is the runner's out-of-memory sentence (run._entry.out_of_memory_words), which names
        # --workers and says whether the same command resumes.
        raise WorkerDied(
            "a worker process ended before it finished its work, most often because the computer ran out of memory"
        ) from exc


def _end_pool(pool: concurrent.futures.ProcessPoolExecutor, *, finished: bool) -> None:
    """Shut ``pool`` down: waiting for it when every participant was answered, else ending its workers at once.

    A stop or an error leaves workers computing participants whose answers nobody will read; waiting for them
    could take minutes. ``ProcessPoolExecutor`` offers no way to end a running task, so its processes
    (``_processes``, private but stable since Python 3.2) are terminated.
    """
    if finished:
        pool.shutdown(wait=True)
        return
    workers = list((getattr(pool, "_processes", None) or {}).values())
    pool.shutdown(wait=False, cancel_futures=True)
    for worker in workers:
        if worker.is_alive():
            worker.terminate()
    for worker in workers:
        worker.join(timeout=10)


def _gigabytes(n_bytes: float) -> str:
    return f"{n_bytes / 1e9:.1f} GB"


def _pool_outcomes(participants: Sequence[str], *, process: Callable[[str], dict],
                   sweep: Callable[[dict], dict] | None, optional_tables: tuple[str, ...],
                   workers: int, memory: Mapping[str, float] | None = None,
                   budget_bytes: float | None = None) -> Iterator[Outcome]:
    """Each participant's answer, in the order given, computed in ``workers`` processes.

    At most :data:`_AHEAD_PER_WORKER` per worker are submitted beyond the one being waited on, so the answers
    held while an earlier one is still computing stay few.

    With ``memory`` (each participant's estimated peak, ``build_cost.memory_by_participant``) and ``budget_bytes``
    (the memory free when the build started), a participant is started only when :func:`build_cost.admits` it: the
    estimates of those running and its own fit in the budget, or nobody is running. Otherwise it waits for one to
    finish, and every later one waits behind it: the order never changes, only how many run at once. A participant
    with no estimate counts as the largest estimated.

    Raises
    ------
    WorkerDied
        If a worker process ended without answering.
    """
    pool = concurrent.futures.ProcessPoolExecutor(max_workers=workers, initializer=_install,
                                                  initargs=(process, sweep, optional_tables))
    order = list(participants)
    gated = memory is not None and budget_bytes is not None
    largest = max(memory.values(), default=0.0) if gated else 0.0
    needs = [float(memory.get(p, largest)) if gated else 0.0 for p in order]
    futures: dict[int, concurrent.futures.Future] = {}
    running: dict[int, float] = {}  # submitted and not yet finished: its estimate
    head = admitted = 0
    said_waiting = -1
    finished = False
    try:
        while head < len(order):
            while admitted < len(order) and admitted - head < workers * (1 + _AHEAD_PER_WORKER):
                if gated and not build_cost.admits(running.values(), needs[admitted], budget_bytes=budget_bytes,
                                                   workers=workers):
                    if said_waiting != admitted:
                        print(f"{order[admitted]}: waits for room (about {_gigabytes(needs[admitted])} beside "
                              f"{_gigabytes(sum(running.values()))} running, {_gigabytes(budget_bytes)} free at the "
                              "start)", flush=True)
                        said_waiting = admitted
                    break
                with _worker_died_on_broken_pool():
                    futures[admitted] = pool.submit(_compute_installed, order[admitted])
                running[admitted] = needs[admitted]
                admitted += 1
            # Wait only on those still computing: an answer already in, held until its turn, would make the wait
            # return at once and this process spin on a core the workers need.
            pending = [future for future in futures.values() if not future.done()]
            if pending:
                concurrent.futures.wait(pending, timeout=_WAIT_SLICE_S,
                                        return_when=concurrent.futures.FIRST_COMPLETED)
            for index in [i for i in running if futures[i].done()]:
                del running[index]
            while head in futures and futures[head].done():
                with _worker_died_on_broken_pool():
                    outcome = futures.pop(head).result()
                # Leaves ``running`` where it leaves ``futures``: one that finished while the caller held an earlier
                # answer was never seen done above, and is handed on here without passing there again.
                running.pop(head, None)
                head += 1
                yield outcome
        finished = True
    finally:
        _end_pool(pool, finished=finished)


def _outcomes(participants: Sequence[str], *, process: Callable[[str], dict],
              sweep: Callable[[dict], dict] | None, optional_tables: tuple[str, ...],
              workers: int, memory: Mapping[str, float] | None = None,
              budget_bytes: float | None = None) -> Iterator[Outcome]:
    """Each participant's answer, in the order given: here, one at a time, or in a pool of ``workers``."""
    n_workers = min(workers, len(participants))
    if n_workers > 1:
        yield from _pool_outcomes(participants, process=process, sweep=sweep, optional_tables=optional_tables,
                                  workers=n_workers, memory=memory, budget_bytes=budget_bytes)
        return
    for participant in participants:
        yield _compute(process, sweep, optional_tables, participant)


def run_batches(
    root: Path,
    plan: pd.DataFrame,
    *,
    process: Callable[[str], dict],
    epoch_length_s: int,
    aggregate_to: int | None,
    overwrite: bool,
    sweep: Callable[[dict], dict] | None = None,
    feature_slug: str | None = None,
    feature_config: dict | None = None,
    qc_extra: Callable[[dict], dict] | None = None,
    describe: Callable[[dict, dict | None], list[str]] | None = None,
    desc: str = "Preprocessing (batches)",
    command: str = "a RISE UP preprocessing run",
    optional_tables: tuple[str, ...] = (),
    build_settings: BuildSettings | None = None,
    workers: int = 1,
    memory_bytes: Mapping[str, float] | None = None,
    memory_budget_bytes: float | None = None,
    subset_options: Sequence[str] = (),
) -> BatchRunResult:
    """Process every pending batch of ``plan`` into the store at ``root``, then finish it.

    See the module docstring for the refusal/crash rule, what ``overwrite`` removes, and what ``workers`` changes
    (only the speed).

    Parameters
    ----------
    root : Path
        Dataset root.
    plan : pandas.DataFrame
        ``canonical.plan_shards`` over the participants to process. One batch is one
        shard, of the canonical tables and of the feature store alike. A resume
        brings the plan the store's shard indexes hold.
    process : callable
        ``participant_id -> subject``, where ``subject`` is
        ``sensors_extraction.extract_canonical_tables``' output. May raise
        ``provenance.ParticipantRefused``.
    epoch_length_s : int
        The resolution ``process`` extracts.
    aggregate_to : int or None
        The coarser resolution ``subject["epochs_aggregated"]`` carries, if any.
    overwrite : bool
        Rebuild every batch, after removing the shards a previous run left.
        ``False`` processes only the batches the store does not yet hold.
    sweep : callable, optional
        ``subject -> {"features": ..., "qc": ...}``, e.g.
        ``sensors_extraction.extract_subject_features`` with the window parameters
        bound. Requires ``feature_slug`` and ``feature_config``.
    feature_slug, feature_config : optional
        ``io/features.config_slug`` and ``io/features.store_config`` for the sweep.
    qc_extra : callable, optional
        ``subject -> dict`` of cohort-specific keys for the QC summary
        (``qc_summary.build_qc_summary(extra=...)``).
    describe : callable, optional
        ``(subject, features or None) -> list of str``: extra log lines per
        participant. May warn.
    desc : str, optional
        The progress bar's label.
    command : str, optional
        The command being run, recorded in the dataset's run marker so a
        refused second run can say what it is waiting for.
    build_settings : build_settings.BuildSettings, optional
        What the build is made with, recorded in the store's build record; a
        resume made with other settings is refused (``canonical.start_build``),
        unless the build holds nobody (:func:`holds_nobody`). Its
        :data:`BATCH_SIZE_SETTING` is the batch size a refused resume names
        (:func:`plan_differences`).
    optional_tables : tuple of str, optional
        The ``canonical.OPTIONAL_TABLES`` this run's pathway writes beside the
        canonical tables (``("sessions",)`` for a pathway whose sessions are
        deployments cut from the data). Each subject carries each one as a
        frame (``subject["sessions"]``); it is written, finalized and coalesced
        with the others, so it is part of the build. Empty (the default) writes
        none: a pathway whose participants file names its sessions has no
        sessions table. When the store completes, an optional table this run
        did not write is removed: it described another build.
    workers : int, optional
        Processes computing participants at once; 1 (the default) computes them in this process. With more,
        ``process`` and ``sweep`` must be picklable. Never more than the participants to process.
    memory_bytes : mapping, optional
        Each participant's estimated peak memory (``build_cost.memory_by_participant``). With ``workers`` above 1,
        a participant starts only when it fits beside those running (``build_cost.admits``), and otherwise waits:
        fewer run at once while large recordings are processed, in the same order. ``None`` runs ``workers`` at
        once whatever their size.
    memory_budget_bytes : float, optional
        The memory those estimates must fit in; ``None`` is the memory free when the build starts
        (``io.processes.memory_free_bytes``), what the other programs leave.
    subset_options : sequence of str, optional
        The runner's options that choose which participants are processed (``("--participants",)``), which a refused
        resume names in its way out (:func:`plan_differences`); empty names none.

    Returns
    -------
    BatchRunResult

    Raises
    ------
    ValueError
        If ``sweep`` is given without ``feature_slug`` and ``feature_config``.
    io.run_marker.RunInProgress
        If another run is writing this dataset. Nothing has been touched.
    build_settings.BuildSettingsMismatch
        If this run resumes a build begun with other settings or software
        (``canonical.start_build``), or whose shards were written to another
        plan: another batch size or other participants (:func:`plan_differences`,
        checked first, before anything is written); or, with ``sweep``, whose
        feature set was computed with other settings
        (``features.resume_differences``). No participant has been processed.
        Never over a build that holds nobody (:func:`holds_nobody`), which the run starts afresh.
    ParticipantOutOfMemory
        If the computer ran out of memory while a participant was processed, here or in a worker process. Its
        batch is not written; what was written before it is kept, and a resume redoes that batch.
    WorkerDied
        If a worker process ended without answering (``workers`` above 1). What was written is kept.
    """
    if sweep is not None and (feature_slug is None or feature_config is None):
        raise ValueError("a sweep needs feature_slug and feature_config")
    if workers < 1:
        raise ValueError(f"workers must be at least 1, got {workers}")
    root = Path(root)
    optional_tables = _check_optional(optional_tables)
    written_tables = (*canonical.COMPUTED_TABLES, *optional_tables)
    resolutions = epoch_resolutions(epoch_length_s, aggregate_to)
    all_batches = sorted({int(i) for i in plan["shard_idx"]})

    # Held from before the overwrite clean-up to the end: while a run is writing
    # this dataset, a second one is refused, and so is this one while a model
    # run reads the canonical tables (io/run_marker).
    with run_marker.hold(root, command=command, writes=run_marker.parts(tables=True)):
        # An unfinished build that holds nobody has nothing to mix with, and
        # starts afresh, its empty batches removed. Otherwise a resume brings
        # the plan its shards were written to, checked first, so a refusal has
        # touched nothing.
        afresh = not overwrite and holds_nobody(root, resolutions)
        if not overwrite and not afresh:
            _refuse_another_plan(root, plan, list(_tables(resolutions, optional_tables)), build_settings,
                                 subset_options)
            if sweep is not None:
                _refuse_other_feature_settings(root, feature_slug, feature_config, build_settings)
        # The build record opens before anything is deleted, and a sweep in
        # this run records which build it was computed from.
        build_id = canonical.start_build(root, command=command, overwrite=overwrite or afresh,
                                         settings=build_settings)
        # The build's refusals, and the participants it made without a sensor, kept across its runs: empty for a
        # new build, and for one begun before the keys were recorded, which this run resumes.
        canonical.record_refusals(root)
        canonical.record_without_sensors(root)
        if feature_config is not None:
            feature_config = {**feature_config, "canonical_build_id": build_id}
        if overwrite or afresh:
            discard_shards(root, resolutions, feature_slug=feature_slug if sweep is not None else None,
                           said=_OVERWRITE_REMOVED if overwrite else _NOBODY_REMOVED)
            pending = all_batches
        else:
            pending = sorted(pending_batches(root, plan, resolutions, optional_tables))
        already_done = len(all_batches) - len(pending)
        if already_done:
            print(
                f"\nResuming: {already_done} of {len(all_batches)} batch(es) already written; "
                f"{len(pending)} to do."
            )

        refused: list[tuple[str, str]] = []
        failed: list[tuple[str, str]] = []
        crashed_batches: list[int] = []
        not_aggregated: set[str] = set()  # columns the longer epochs leave empty though the shorter ones hold values
        n_written = 0
        # One per run: a shard index or config.json is compared once, not once per batch.
        canonical_sync: set = set()
        features_sync: set = set()

        members_of = {
            shard_idx: [str(x) for x in plan.loc[plan["shard_idx"] == shard_idx, "participant_id"]]
            for shard_idx in pending
        }
        # Every pending participant's answer, in plan order: computed here, or by a pool
        # of workers ahead of the writing below. Closed on the way out, so a stop or an
        # error ends the workers at once.
        budget = None
        if memory_bytes and workers > 1:
            budget = memory_budget_bytes if memory_budget_bytes is not None else processes.memory_free_bytes()
            if budget is not None:
                print(f"Up to {workers} participants at once, while their estimated memory fits in the "
                      f"{_gigabytes(budget)} free at the start; fewer beside the largest recordings.")
        answers = _outcomes(
            [participant for shard_idx in pending for participant in members_of[shard_idx]],
            process=process, sweep=sweep, optional_tables=optional_tables, workers=workers,
            memory=memory_bytes if budget is not None else None, budget_bytes=budget,
        )
        with contextlib.closing(answers) as outcomes:
            for shard_idx in tqdm(pending, desc=desc):
                members = members_of[shard_idx]
                batch: dict[str, list[pd.DataFrame]] = {
                    name: [] for name in (*canonical.STORE_TABLES, "epochs_aggregated",
                                          *features_io.FEATURE_TABLES)
                }
                summaries: list[tuple[str, dict]] = []
                refused_here: list[tuple[str, str]] = []
                crashed = False

                for participant, outcome in zip(members, itertools.islice(outcomes, len(members)), strict=True):
                    if outcome[0] == OUT_OF_MEMORY:
                        # Before anything of this batch is written: it stays pending, and a resume redoes it.
                        raise ParticipantOutOfMemory(participant, outcome[1])
                    if outcome[0] == "refused":
                        refused_here.append((participant, outcome[1]))
                        print(f"{participant}: REFUSED -- {outcome[1]}")
                        continue
                    if outcome[0] == "failed":
                        failed.append((participant, outcome[1]))
                        print(f"{participant}: FAILED -- {outcome[1]}", file=sys.stderr)
                        crashed = True
                        continue
                    _, subject, features, seconds = outcome

                    for name in written_tables:
                        batch[name].append(subject[name])
                    if subject["epochs_aggregated"] is not None:
                        batch["epochs_aggregated"].append(subject["epochs_aggregated"])
                        not_aggregated.update(c for c in schema.NON_AGGREGABLE_SIGNALS
                                              if subject["epochs"][c].notna().any())
                    if features is not None:
                        batch["windowed_features"].append(features["features"])
                        batch["window_qc"].append(features["qc"])
                    summaries.append((
                        subject["participant_id"],
                        qc_summary.build_qc_summary(
                            subject_id=participant,
                            participant_id=subject["participant_id"],
                            provenance=subject["provenance"],
                            intervals=subject["intervals"],
                            daily=subject["daily"],
                            extra=qc_extra(subject) if qc_extra is not None else None,
                        ),
                    ))

                    daily, intervals = subject["daily"], subject["intervals"]
                    print(
                        f"{participant}: {len(subject['epochs']):,} epochs, "
                        f"{len(daily):,} days ({int(daily['is_valid_day'].sum())} valid), "
                        f"{len(intervals):,} nights ({int((~intervals['night_qc_pass']).sum())} QC-failing) "
                        f"[{seconds:.1f}s]"
                    )
                    print(f"    {format_provenance(subject['provenance'])}")
                    if features is not None:
                        n_pass = int(features["qc"]["qc_pass"].sum())
                        print(f"    {len(features['features']):,} windows ({n_pass} QC-passing)")
                    for line in describe(subject, features) if describe is not None else []:
                        print(f"    {line}")

                refused += refused_here
                if crashed:
                    crashed_batches.append(shard_idx)
                    continue

                # The refusals, the members made without a sensor and the QC first, then the shards: a kill between
                # the two resumes this batch, rather than past a batch whose refusals or quality records never landed. Every
                # member's entry is set anew, so one refused in a batch that never landed and built now leaves the
                # list; the record is written only when a list changes. Who lacked a sensor is read from the quality
                # records about to be written (qc_summary.sensors_lacking), the one rule for it.
                canonical.record_refusals(root, refused_here, members=members)
                canonical.record_without_sensors(
                    root, [(participant_id, qc_summary.sensors_lacking(summary)) for participant_id, summary in summaries],
                    members=members)
                for participant_id, summary in summaries:
                    qc_summary.write_qc_summary(canonical.qc_path(root, participant_id), summary)
                if sweep is not None:
                    features_io.write_feature_shard(
                        {name: batch_frame(batch[name], name) for name in features_io.FEATURE_TABLES},
                        root,
                        slug=feature_slug,
                        shard_idx=shard_idx,
                        shard_index=plan,
                        config=feature_config,
                        # The runner's flag, not True: on a resume the store must COMPARE
                        # config.json with this run's thresholds and refuse a disagreement,
                        # which is the sidecar's whole purpose. Under overwrite the
                        # configuration directory is already gone (discard_shards), so
                        # the first batch still writes a fresh config.json.
                        overwrite=overwrite,
                        sync_cache=features_sync,
                    )
                canonical.write_canonical_shard(
                    {name: batch_frame(batch[name], name) for name in written_tables},
                    root,
                    shard_idx=shard_idx,
                    shard_index=plan,
                    epoch_length_s=epoch_length_s,
                    overwrite=overwrite,
                    sync_cache=canonical_sync,
                )
                if aggregate_to is not None:
                    # A second call: one call carries one epochs frame, so two resolutions
                    # cannot land in one file.
                    canonical.write_canonical_shard(
                        {"epochs": batch_frame(batch["epochs_aggregated"], "epochs")},
                        root,
                        shard_idx=shard_idx,
                        shard_index=plan,
                        epoch_length_s=aggregate_to,
                        overwrite=overwrite,
                        sync_cache=canonical_sync,
                    )
                n_written += len(summaries)

        complete = False
        written: list[tuple[str, Path]] = []
        feature_store_complete = None
        if failed:
            print(
                f"\n{len(crashed_batches)} batch(es) held a crashed participant and were not "
                "written. The build is left unfinished: no table was marked complete. Run the command again without "
                "--overwrite once the cause is fixed to retry exactly those batches. Where the fix "
                "installs or changes a library (a missing module), the resume may be refused, since "
                "the build records the library versions it began with: then rebuild with --overwrite.",
                file=sys.stderr,
            )
        elif n_written == 0 and not _held_before(root, plan, set(all_batches) - set(pending)):
            print(
                "\nNo participant produced a canonical table. The tables were left unfinished: "
                "they carry no completion marker, so a validating read will refuse them."
                + (" This dataset folder holds no participant, so the next run starts a new build with the "
                   "options it is given: change what each participant was refused for, and run the command "
                   "again." if holds_nobody(root, resolutions) else ""),
                file=sys.stderr,
            )
        else:
            for length in resolutions:
                # Fills only the coverage shards missing beside a kept epochs shard;
                # epochs already coalesced (a resumed coalesce) had theirs derived first.
                if canonical.canonical_shard_dir(root, "epochs", epoch_length_s=length).is_dir():
                    canonical.derive_coverage(root, epoch_length_s=length, progress=False)
            # Every table finalized before any is coalesced: a kill in between
            # leaves every table complete, and the resume only coalesces. A table
            # the resumed run already coalesced has no shard directory to finalize.
            tables = list(_tables(resolutions, optional_tables))
            for table, length in tables:
                if canonical.canonical_shard_dir(root, table, epoch_length_s=length).is_dir():
                    canonical.finalize_canonical_table(root, table, shard_index=plan, epoch_length_s=length)
            for table, length in tables:
                path = canonical.coalesce_canonical_table(
                    root, table, shard_index=plan, epoch_length_s=length, progress=False
                )
                written.append((f"{table}@{length}s" if length is not None else table, path))
            # The store holds what this build wrote: an optional table a previous
            # build left (it is not this run's) would describe sessions that are no
            # longer these, while reading as complete.
            for table in canonical.OPTIONAL_TABLES:
                stale = canonical.canonical_path(root, table)
                if table not in optional_tables and paths.exists(stale, None):
                    paths.remove_file(stale, None)
                    print(f"  removed {stale}: a previous build's {table} table, not this build's")
            # Likewise a previous build's table at a resolution this build does
            # not write (a rebuild with --aggregate-to off), which would read as
            # complete under this build's record.
            for table, length in canonical.discard_other_resolutions(root, resolutions):
                print(f"  removed {table}@{length}s: a previous build's table, at an epoch length this build "
                      "does not write")
            canonical.finish_build(root, build_id, **recorded_rates(root))
            complete = True
            if sweep is not None:
                feature_store_complete = features_io.finalize_feature_store(root, feature_slug, plan)

        note = not_aggregated_note(not_aggregated, epoch_length_s, aggregate_to) if aggregate_to is not None else None
        return BatchRunResult(
            n_written=n_written,
            refused=tuple(refused),
            failed=tuple(failed),
            n_batches=len(all_batches),
            n_batches_already_done=already_done,
            n_batches_pending=len(crashed_batches),
            complete=complete,
            written=tuple(written),
            feature_dir=features_io.config_dir(root, feature_slug) if sweep is not None else None,
            feature_store_complete=feature_store_complete,
            notes=() if note is None else (note,),
        )

def without_sensors_lines(root: Path) -> list[str]:
    """The end-of-run report's lines on the participants the build made without a sensor; none when there are none.

    Read from the build record (``canonical.recorded_without_sensors``), so a resumed build names those an earlier
    run made: per sensor, how many lacked it in every session and how many in some, each group with its participants.
    """
    recorded = canonical.recorded_without_sensors(root)
    if not recorded:
        return []
    people = {participant for groups in recorded.values() for ids in groups.values() for participant in ids}
    lines = [f"\n{len(people)} participant(s) built without a sensor in some or all of their sessions, kept in the "
             f"build record ({canonical.build_record_path(root)}): its columns are empty for those sessions, and each "
             "participant's quality record says which sessions lacked it and why:"]
    words = {canonical.IN_EVERY_SESSION: "in every session", canonical.IN_SOME_SESSIONS: "in some sessions"}
    for sensor, groups in recorded.items():
        for group in canonical.WITHOUT_SENSOR_GROUPS:
            if groups[group]:
                lines.append(f"  {sensor} {words[group]}: {len(groups[group])} ({', '.join(groups[group])})")
    return lines


def print_result(result: BatchRunResult, root: Path) -> None:
    """The end-of-run report: the tables written, with what a reader should know of them (``result.notes``), then who
    was refused, then who was built without a sensor, then who failed."""
    if result.feature_dir is not None:
        print(f"\nFeatures in {result.feature_dir}  (complete: {bool(result.feature_store_complete)})")
    if result.complete:
        print(f"\nCanonical tables in {root}:")
        for name, path in sorted(result.written):
            print(f"  {name:16s} -> {path}")
        print(f"  epoch lengths present: {canonical.available_epoch_lengths(root)}")
        for note in result.notes:
            print(f"  note: {note}")
    if result.refused:
        print(
            f"\n{len(result.refused)} participant(s) REFUSED by the adapter and absent from "
            f"the tables -- a decision, not a failure, kept in the build record ({canonical.build_record_path(root)})"
            + (" once their batch is written" if result.failed else "") + ":"
        )
        for participant, reason in result.refused:
            print(f"  {participant}: {reason}")
    for line in without_sensors_lines(root):
        print(line)
    if result.failed:
        print(
            f"\n{len(result.failed)} participant(s) FAILED; their "
            f"{result.n_batches_pending} batch(es) are pending:",
            file=sys.stderr,
        )
        for participant, message in result.failed:
            print(f"  {participant}: {message}", file=sys.stderr)
