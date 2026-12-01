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
why.

Any other exception is a **crash**. A batch with a crashed member writes
**nothing** -- no QC file, no feature shard, no canonical shard -- because a shard is
every one of its participants or none: written without the crashed one, it would be
indistinguishable from a batch whose member was legitimately absent. The plan still
names the batch, so it stays pending, nothing is finalized, and a re-run without
``overwrite`` redoes exactly those batches. The other members of a crashed batch are
still processed, so one run surfaces every crash rather than one per retry; their
rows are recomputed on the retry. ``riseup.run.windowing`` applies the same rule
to the feature store.

A store that holds nobody is not finished. When every participant was refused, in
this run and in the runs it resumes, the store is left unfinalized (exit 1) on every
re-run: a batch written before this run counts as holding someone only when a
member has a per-recording QC record, which is written for every participant
whose rows reach the store, before the batch's shards.

The end of a run finalizes every table, then coalesces every one, so a run killed
during the coalesce leaves every table complete and resumes by coalescing the
rest, recomputing no batch (:func:`pending_batches`).

``overwrite`` starts clean
--------------------------
A rebuild first removes every canonical table a previous run left, in both forms
-- its shard directories and its coalesced single files, at every resolution
(``canonical.discard_for_rebuild``, which a vendor runner calls too) -- and, with a
sweep, the feature configuration directory, and every per-recording QC record
under ``wearables/qc/``. Otherwise a batch that crashes this time would
leave last time's shard in place for a later resume to count as done, a
participant this run refuses would keep last time's QC record beside tables that no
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
QC record and shard itself, batch by batch, exactly as with one. So the files are the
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
from riseup.preprocessing.build_settings import BuildSettings
from riseup.preprocessing.io import canonical, paths, processes, qc_summary, run_marker
from riseup.preprocessing.io import features as features_io
from riseup.preprocessing.provenance import ParticipantRefused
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
        Declined by the adapter by design; absent from the store, not retried.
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


def epoch_resolutions(epoch_length_s: int, aggregate_to: int | None) -> list[int]:
    """The epoch resolutions a run writes: the extracted one, then the aggregate if any."""
    return [epoch_length_s] + ([aggregate_to] if aggregate_to is not None else [])


def _tables(resolutions: list[int], optional_tables: tuple[str, ...] = ()):
    """Every ``(table, epoch_length_s)`` a run writes, ``None`` for the tables with no resolution.

    The canonical tables every build writes, then the optional ones this run's
    pathway writes (``canonical.OPTIONAL_TABLES``; ``sessions`` for a pathway
    whose sessions are deployments cut from the data).
    """
    return canonical.table_resolutions(resolutions, (*canonical.CANONICAL_TABLES, *optional_tables))


def _check_optional(optional_tables: tuple[str, ...]) -> tuple[str, ...]:
    """Refuse a name that is not one of ``canonical.OPTIONAL_TABLES``."""
    unknown = sorted(set(optional_tables) - set(canonical.OPTIONAL_TABLES))
    if unknown:
        raise ValueError(f"optional table(s) {unknown} are not among {canonical.OPTIONAL_TABLES}")
    return tuple(t for t in canonical.OPTIONAL_TABLES if t in optional_tables)


def store_is_complete(root: Path, epoch_length_s: int) -> bool:
    """Whether a **finished** store already holds this resolution's epoch table.

    Finished means coalesced: the single file's existence is what "this run already
    happened" looks like. A runner checks it *before* any work, so a re-run that
    would be refused does not first spend hours recomputing what it cannot write.
    """
    return canonical.canonical_path(root, "epochs", epoch_length_s=epoch_length_s).exists()


def store_is_partial(root: Path, resolutions: list[int], optional_tables: tuple[str, ...] = ()) -> bool:
    # ``optional_tables``: those the run writes. A runner whose pathway writes one
    # passes it here, to pending_batches and to run_batches alike, or a store
    # interrupted after that table's shard reads as further along than it is.
    """Whether any shard directory is in the store, i.e. a run was interrupted.

    Every table and resolution, since a run can be killed between two of them.
    **Asked before** :func:`store_is_complete`: a run killed while coalescing has
    both representations (its epochs coalesced, a later table still in shards),
    and asking about shards first is what makes the re-run resume it rather than
    refuse it.
    """
    return any(
        canonical.canonical_shard_dir(root, table, epoch_length_s=length).is_dir()
        for table, length in _tables(resolutions, _check_optional(optional_tables))
    )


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


def _held_before(root: Path, plan: pd.DataFrame, done: set[int]) -> bool:
    """Whether a batch written before this run holds anyone: a member with a QC record.

    A batch writes its members' QC records before its shards, and a member it
    refused gets none, so a written batch whose members have no record holds
    nobody (``batch_frame``'s empty tables).
    """
    members = plan.loc[plan["shard_idx"].isin(done), "participant_id"]
    return any(canonical.qc_path(root, str(participant)).exists() for participant in members)


def discard_shards(root: Path, resolutions: list[int], *, feature_slug: str | None) -> None:
    """Remove what a previous run left, before a rebuild writes.

    The store's own discard (:func:`canonical.discard_for_rebuild`, which a
    vendor runner calls too): every canonical table in both forms, its shard
    directory and its coalesced single file, the optional tables' included, at
    every resolution present, and every per-recording QC record under
    ``wearables/qc/`` (the runners' reconciliation JSONs beside them are kept).
    Then, when ``feature_slug`` is given, that feature configuration directory
    -- ``None`` leaves ``features/`` alone. Says what it removed, so a rebuild
    that then crashes has said where the previous build went.
    """
    removed = canonical.discard_for_rebuild(root, resolutions)
    if removed.single_files or removed.tables or removed.qc_records:
        print(f"--overwrite: removed the previous build: {removed.single_files} table file(s), "
              f"{removed.shard_files} shard file(s) in {removed.tables} shard folder(s), "
              f"{removed.qc_records} QC record(s)")
    if feature_slug is not None:
        paths.remove_tree(features_io.config_dir(root, feature_slug), None)


def format_provenance(provenance: dict) -> str:
    """One line on the time axis, the re-grid and calibration, printed per participant.

    Printed rather than documented once because the time axis is the most important
    caveat on a cohort's timestamps (``reconstructed`` on the Empatica devices).
    """
    parts = [f"time_axis={provenance['time_axis']}"]
    resampling = provenance["resampling"]
    if resampling is None:
        parts += ["resampling=off", f"fs={provenance['fs']}"]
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
#: ``("refused", reason)`` or ``("failed", "Type: message")``.
Outcome = tuple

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
    refusal's words and a crash's are the ones :func:`run_batches` records.
    """
    started = time.time()
    try:
        subject = process(participant)
        lacking = [name for name in optional_tables if name not in subject]
        if lacking:
            # A crash, not a refusal: the pathway owes these tables for every participant.
            raise KeyError(f"the subject carries no {lacking} table, which this run writes")
        features = sweep(subject) if sweep is not None else None
    except ParticipantRefused as exc:
        return ("refused", str(exc))
    except Exception as exc:  # noqa: BLE001 -- one bad recording must not cost the run
        return ("failed", f"{type(exc).__name__}: {exc}")
    return ("ok", subject, features, time.time() - started)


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
                try:
                    outcome = futures.pop(head).result()
                except concurrent.futures.process.BrokenProcessPool as exc:
                    raise WorkerDied(
                        "a worker process ended without finishing its participant; most often the computer ran out "
                        "of memory. Everything already written is kept: run again with fewer workers (--workers) "
                        "to resume."
                    ) from exc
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
        shard, of the canonical tables and of the feature store alike.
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
        resume made with other settings is refused (``canonical.start_build``).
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

    Returns
    -------
    BatchRunResult

    Raises
    ------
    ValueError
        If ``sweep`` is given without ``feature_slug`` and ``feature_config``.
    io.run_marker.RunInProgress
        If another run is writing this dataset. Nothing has been touched.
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
    # this dataset, a second one is refused (io/run_marker).
    with run_marker.hold(root, command=command):
        # The build record opens before anything is deleted, and a sweep in
        # this run records which build it was computed from.
        build_id = canonical.start_build(root, command=command, overwrite=overwrite, settings=build_settings)
        if feature_config is not None:
            feature_config = {**feature_config, "canonical_build_id": build_id}
        if overwrite:
            discard_shards(root, resolutions, feature_slug=feature_slug if sweep is not None else None)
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
                crashed = False

                for participant, outcome in zip(members, itertools.islice(outcomes, len(members)), strict=True):
                    if outcome[0] == "refused":
                        refused.append((participant, outcome[1]))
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

                if crashed:
                    crashed_batches.append(shard_idx)
                    continue

                # QC first, then the shards: a kill between the two resumes this batch,
                # rather than past a batch whose QC files never landed.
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
                "written. The store is left PENDING: nothing was finalized. Re-run without "
                "--overwrite once the cause is fixed to retry exactly those batches. Where the fix "
                "installs or changes a library (a missing module), the resume may be refused, since "
                "the build records the library versions it began with: then rebuild with --overwrite.",
                file=sys.stderr,
            )
        elif n_written == 0 and not _held_before(root, plan, set(all_batches) - set(pending)):
            print(
                "\nNo participant produced a canonical table. The store was left UNFINALIZED "
                "-- it carries no completion marker, so a validating read will refuse it.",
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
                print(f"  removed {table}@{length}s: a previous build's table, at a resolution this build "
                      "does not write")
            canonical.finish_build(root, build_id)
            complete = True
            if sweep is not None:
                feature_store_complete = features_io.finalize_feature_store(root, feature_slug, plan)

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
        )

def print_result(result: BatchRunResult, root: Path) -> None:
    """The end-of-run report: the store, then who was refused, then who failed."""
    if result.feature_dir is not None:
        print(f"\nFeature store at {result.feature_dir}  (complete: {bool(result.feature_store_complete)})")
    if result.complete:
        print(f"\nCanonical store at {root}:")
        for name, path in sorted(result.written):
            print(f"  {name:16s} -> {path}")
        print(f"  epoch resolutions present: {canonical.available_epoch_lengths(root)}")
    if result.refused:
        print(
            f"\n{len(result.refused)} participant(s) REFUSED by the adapter and absent from "
            "the store -- a recorded decision, not a failure:"
        )
        for participant, reason in result.refused:
            print(f"  {participant}: {reason}")
    if result.failed:
        print(
            f"\n{len(result.failed)} participant(s) FAILED; their "
            f"{result.n_batches_pending} batch(es) are pending:",
            file=sys.stderr,
        )
        for participant, message in result.failed:
            print(f"  {participant}: {message}", file=sys.stderr)
