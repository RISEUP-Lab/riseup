"""A stream round: every ``pretrain_held_out`` person of the split scored on their own past.

A stream model fits nothing across people, so a round of it is one **setting** applied to each person in
turn: the person's streamed days (``windowing/stream.stream_windows``, whose eligible windows are the noon valid
days the burn-in counts), their features (``windowing/features/day.day_features``, less the common-mode term where
the experiment has one, their stratum's, ``models.novelty.common_mode``) and their knowledge dates, scored online
(``models.novelty.scorer.score_person``; :func:`score_people` for the other kinds). Nothing crosses people, so the people are scored in any order,
in parallel processes, and the round's two tables are written **in parts**, one per canonical shard
batch (``runs.write_score_part``), each through the gate: no step holds a round's whole table.

**What a round reads**, one canonical shard at a time and only for the people it scores: ``epochs`` at
3600 s (:data:`windowing.stream.STREAM_EPOCH_COLUMNS`) and ``intervals``
(:data:`~riseup.preprocessing.windowing.stream.STREAM_INTERVAL_COLUMNS`); never ``daily``, whose valid days are
calendar days. :func:`price` states the bytes before anything is read; each round reads its inputs once (a read
shared across rounds is not built: the search service calls its objective once per trial).

**What a round records of how it was scored** (:data:`ROUND_MARKS`): its manifest carries them, and a complete round
is reused only when they match (:func:`check_reused`), so a round scored under another burn-in count or restart rule
(one made before a silence started a new burn-in with the reference kept, or before the comparator had a burn-in) is
refused rather than read as current.

:class:`StreamTask` is what every round of one task reads beside its setting: the people, their
knowledge dates (the ``anchors`` and ``resumes`` events labellings), the task's day and silence settings
and the experiment's ``day`` block. :func:`score_round` scores and writes one round's parts and returns
how many it wrote.
"""

from __future__ import annotations

import concurrent.futures
import dataclasses
import typing as t

import pandas as pd
from tqdm.auto import tqdm

from riseup.models import schema as models_schema
from riseup.models.io import runs
from riseup.models.novelty import common_mode
from riseup.models.novelty import population_reference as reference_mod
from riseup.models.novelty import recent_change as recent_mod
from riseup.models.novelty import scorer as scorer_mod
from riseup.preprocessing import schema
from riseup.preprocessing.io import canonical
from riseup.preprocessing.io import paths, processes
from riseup.preprocessing.windowing import stream
from riseup.preprocessing.windowing.features import day as day_features

__all__ = [
    "PROCESS_BYTES",
    "READS",
    "ROUND_MARKS",
    "PartCost",
    "RoundOutOfDate",
    "StreamTask",
    "batches",
    "check_reused",
    "default_workers",
    "price",
    "score_part",
    "score_parts",
    "score_people",
    "score_round",
]

#: What a stream round reads of each canonical table.
READS: dict[str, tuple[str, ...]] = {"epochs": stream.STREAM_EPOCH_COLUMNS, "intervals": stream.STREAM_INTERVAL_COLUMNS}

#: What a stream round's manifest records of how its scores were made (module docstring): the scorer's burn-in count
#: and restart rule (``scorer.BURN_IN_MARKS``). Recorded on every round, the comparator's too, and compared whole on
#: reuse (:func:`check_reused`); a change to either changes them, so a round scored under the old rule is refused.
ROUND_MARKS: dict[str, t.Any] = dict(scorer_mod.BURN_IN_MARKS)

#: The memory one stream-round process holds, as a container counts it: measured on the Workbench (an n2-standard-16
#: app, ``--workers 10`` held 15 GiB). Without ``--workers`` a round starts no more processes than
#: the memory this machine lets it use holds at this much each (:func:`default_workers`).
PROCESS_BYTES: int = 3 * 1024**3 // 2

_PID = schema.PARTICIPANT_ID_COLUMN
#: The round id a part that is not written is gated under (:func:`score_part` with no ``run_id``): any id of a
#: stream round's form passes the gate, and this one names no round.
_UNWRITTEN_ROUND = "task-timing-0000000000000000/learner-timing-0000000000000000/setting-0000000000000000/" \
                   "round-stream-0000000000000000"


class RoundOutOfDate(ValueError):
    """A complete stream round whose manifest does not record this code's :data:`ROUND_MARKS`: scored under another
    burn-in count or restart rule, so its scores are not today's."""


def check_reused(manifest: t.Mapping[str, t.Any], run_id: str) -> None:
    """Refuse a complete stream round about to be reused whose manifest does not carry :data:`ROUND_MARKS` as this
    code writes them (module docstring; ``scorer.burn_in_marks_differ``, the one definition of marks that differ).

    Raises
    ------
    RoundOutOfDate
        A mark absent or different, each named, with the way out: ``--overwrite`` scores the round again.
    """
    said = scorer_mod.burn_in_marks_differ(manifest)
    if said is not None:
        raise RoundOutOfDate(
            f"stream round {run_id} {said}, and this code scores under {ROUND_MARKS}: its detector followed the "
            "states otherwise, so its scores are not today's; run the experiment again with --overwrite to score it "
            "again")


@dataclasses.dataclass(frozen=True)
class StreamTask:
    """What every stream round of one task reads beside its setting (module docstring).

    Attributes
    ----------
    people : tuple of str
        The split's ``pretrain_held_out`` people, sorted: whom each round scores.
    known, over : pandas.DataFrame
        The ``anchors`` and ``resumes`` events labellings' rows (``participant_id``, ``label_start``).
    epoch_length_s, day_start_hour, min_worn_hours, reset_after_days, min_history_days : int
        The task's unit and burn-in (``tasks.spec.UnitSpec``, ``TaskSpec.min_history_days``); the last two set every
        detector's states, the comparator's too (``scorer.window_states``).
    max_signal_value : float or None
    hourly_wear_rule : str
        The experiment's ``day`` block: the hourly step cap and the wear rule of the step features.
    domains : mapping
        The rung's domains: each domain's features, in order.
    features : tuple of str
        The rung's feature list (``models.novelty.experiment.rung_features``): what ``day_features`` computes and
        the scorer scores.
    common_mode : common_mode.Adjustment or None
        The common-mode term the experiment subtracts (``models.novelty.common_mode.Adjustment``: each stratum's term,
        wide, narrowed to ``features``, and each scored person's stratum), or ``None`` for an experiment without one:
        each person's features enter the scorer less their stratum's term (``Adjustment.apply``).
    population_reference : population_reference.Reference or None
        The population comparator's table and the scored people's cells, read by a
        round whose configuration is a ``population_reference.Config`` (:func:`score_people`), and only then; ``None``
        for every other round.
    """

    people: tuple[str, ...]
    known: pd.DataFrame
    over: pd.DataFrame
    epoch_length_s: int
    day_start_hour: int
    min_worn_hours: int
    reset_after_days: int
    min_history_days: int
    max_signal_value: float | None
    hourly_wear_rule: str
    domains: t.Mapping[str, t.Sequence[str]]
    features: tuple[str, ...]
    common_mode: common_mode.Adjustment | None
    population_reference: reference_mod.Reference | None = None

    def events_of(self, people: t.Collection[str]) -> dict[str, scorer_mod.PersonEvents]:
        """Each person's knowledge dates (``scorer.PersonEvents``)."""
        wanted = set(people)

        def by_person(rows: pd.DataFrame) -> dict[str, pd.DatetimeIndex]:
            rows = rows.loc[rows[_PID].astype(str).isin(wanted)]
            return {str(p): pd.DatetimeIndex(sorted(g["label_start"]))
                    for p, g in rows.groupby(rows[_PID].astype(str), sort=True)}

        known, over = by_person(self.known), by_person(self.over)
        empty = pd.DatetimeIndex([])
        return {p: scorer_mod.PersonEvents(known=known.get(p, empty), over=over.get(p, empty)) for p in wanted}


def _index(root, table: str, *, epoch_length_s: int, filesystem) -> pd.DataFrame | None:
    return canonical.read_shard_index(root, table, epoch_length_s=epoch_length_s if table == "epochs" else None,
                                      filesystem=filesystem)


def batches(root: paths.StorePath, people: t.Collection[str], *, epoch_length_s: int,
            filesystem=None) -> list[list[str]]:
    """The people grouped by the ``epochs`` shard holding them, in shard order: one read and one part per batch.

    A single-file store is one batch. A person the store holds no epoch of is in no batch (and gets no score).
    """
    wanted = set(str(p) for p in people)
    index = _index(root, "epochs", epoch_length_s=epoch_length_s, filesystem=filesystem)
    if index is None:
        return [sorted(wanted)] if wanted else []
    held = index.loc[index["participant_id"].astype(str).isin(wanted)]
    return [sorted(g["participant_id"].astype(str)) for _, g in held.groupby("shard_idx", sort=True)]


def price(root: paths.StorePath, people: t.Collection[str], *, epoch_length_s: int,
          filesystem=None) -> dict[str, int | None]:
    """The bytes one round reads, per table (module docstring): the named columns of the shards holding ``people``,
    from parquet footers; ``None`` for a table that could not be priced."""
    wanted = set(str(p) for p in people)
    fmt = canonical.resolve_format(root, None, filesystem)
    out: dict[str, int | None] = {}
    for table, columns in READS.items():
        index = _index(root, table, epoch_length_s=epoch_length_s, filesystem=filesystem)
        shards = None if index is None else set(
            index.loc[index["participant_id"].astype(str).isin(wanted), "shard_idx"].astype(int))
        try:
            files = canonical.table_files(root, table, shards=shards, epoch_length_s=epoch_length_s if table == "epochs"
                                          else None, filesystem=filesystem)
            out[table] = canonical.column_bytes(files, list(columns), tabular_format=fmt, filesystem=filesystem) \
                if shards is None or shards else 0
        except (FileNotFoundError, OSError):
            out[table] = None
    return out


def _read(root, members: list[str], *, epoch_length_s: int, filesystem) -> dict[str, pd.DataFrame]:
    out = {}
    for table, columns in READS.items():
        out[table] = canonical.read_canonical_tables(
            root, tables=[table], epoch_length_s=epoch_length_s if table == "epochs" else None,
            participant_ids=members, require_complete=True, filesystem=filesystem, progress=False,
            columns=[c for c in columns if c != _PID])[table]
    return out


def _groups(frame: pd.DataFrame) -> dict[str, pd.DataFrame]:
    if frame.empty:
        return {}
    return {str(p): g for p, g in frame.groupby(frame[_PID].astype(str), sort=False)}


def score_people(tables: t.Mapping[str, pd.DataFrame], people: t.Sequence[str], task: StreamTask,
                 config: scorer_mod.ScorerConfig, *, levels: dict | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Each of ``people``'s scores from their rows of ``tables`` (``epochs``, ``intervals``; any other table is not
    read), concatenated: ``(scores, feature_scores)``, long (``participant_id``, ``date``, ``output``, ``value``). Pure.

    A ``population_reference.Config`` scores every person by the population comparator
    (``population_reference.score_person``) against ``task.population_reference``, with no common-mode term
    (same date, so no season term); ``levels``, when given, then counts each scored statistic's cell level into it.
    Any other configuration is a per-person detector's, read less the common-mode term where the task holds one: a
    ``recent_change.Config`` is scored by ``recent_change.score_person``, every other by ``scorer.score_person``.

    Raises
    ------
    ValueError
        A comparator round with no ``population_reference`` or with a common-mode term; a feature the scorer scores
        and the task does not compute.
    """
    comparator = isinstance(config, reference_mod.Config)
    if comparator and task.population_reference is None:
        raise ValueError("a population comparator round scores against the task's population_reference, and it has "
                         "none")
    if comparator and task.common_mode is not None:
        raise ValueError("a population comparator round subtracts no common-mode term: it compares people on the same "
                         "date")
    unread = sorted(set(config.features) - set(task.features))
    if unread:
        raise ValueError(f"the scorer scores {unread}, which the task's feature list {list(task.features)} does not "
                         "compute: both are the rung's (models.novelty.experiment.rung_features)")
    epochs, intervals = (_groups(tables[name]) for name in ("epochs", "intervals"))
    events = task.events_of(people)
    scores, features = [], []
    for person in people:
        rows = epochs.get(person)
        if rows is None or rows.empty:
            continue
        days = stream.stream_windows(rows, intervals.get(person), day_start_hour=task.day_start_hour,
                                     min_worn_hours=task.min_worn_hours, epoch_length_s=task.epoch_length_s)
        frame = day_features.day_features(days, max_signal_value=task.max_signal_value,
                                          hourly_wear_rule=task.hourly_wear_rule, features=task.features)
        if comparator:
            s, f = reference_mod.score_person(days, frame, events[person], config, task.population_reference,
                                              min_history_days=task.min_history_days,
                                              reset_after_days=task.reset_after_days, levels=levels)
            scores.append(s)
            features.append(f)
            continue
        if task.common_mode is not None:
            frame = task.common_mode.apply(person, frame, days.dates)
        score_person = recent_mod.score_person if isinstance(config, recent_mod.Config) else scorer_mod.score_person
        s, f = score_person(days, frame, events[person], config)
        scores.append(s)
        features.append(f)
    return _concat(scores), _concat(features)


def _concat(frames: list[pd.DataFrame]) -> pd.DataFrame:
    if not frames:
        return pd.DataFrame({_PID: pd.Series(dtype="string"), "date": pd.Series(dtype="datetime64[ns]"),
                             "output": pd.Series(dtype="string"), "value": pd.Series(dtype="float64")})
    return pd.concat(frames, ignore_index=True)


def _with_run_id(frame: pd.DataFrame, run_id: str) -> pd.DataFrame:
    out = frame.copy()
    out.insert(0, "run_id", pd.array([run_id] * len(out), dtype="string"))
    out[_PID] = out[_PID].astype("string")
    out["output"] = out["output"].astype("string")
    return out[list(models_schema.SCORE_COLUMNS)]


@dataclasses.dataclass(frozen=True)
class PartCost:
    """What one part cost, measured inside the process that scored it (:func:`score_part`).

    Attributes
    ----------
    part : int
    people, windows, rows : int
        The people scored, their windows with a daily score, and the rows of both score tables.
    read_seconds, score_seconds, write_seconds : float
        Wall time reading the part's people, scoring them, and gating, encoding and writing both tables (without
        a ``run_id``, gating and encoding only: nothing is written).
    cpu_seconds : float
        The process's CPU time over the part, every thread, user and system (``time.process_time``).
    peak_rss_bytes : int or None
        The process's peak resident memory so far (``runs.peak_rss_bytes``); ``None`` where the platform has no
        ``resource`` module.
    levels : dict or None
        A population comparator part's counts of its scored statistics by cell level
        (``population_reference.merge_levels``' form); ``None`` for a per-person detector's part.
    """

    part: int
    people: int
    windows: int
    rows: int
    read_seconds: float
    score_seconds: float
    write_seconds: float
    cpu_seconds: float
    peak_rss_bytes: int | None
    levels: dict | None = None


def score_part(root: paths.StorePath, members: t.Sequence[str], part: int, *, task: StreamTask,
               config: scorer_mod.ScorerConfig, run_id: str | None, filesystem=None) -> PartCost:
    """Read ``members`` (one canonical shard's people), score them and write the round's part ``part``.

    The whole part runs in one process -- the read, the scoring and the write -- and only its cost comes back, so
    a pool of these keeps every process busy and nothing large crosses between processes (:func:`score_parts`).
    With ``run_id`` ``None`` nothing is written: both tables are gated and encoded in memory, for timing.
    """
    import time

    cpu, started = time.process_time(), time.perf_counter()
    tables = _read(root, list(members), epoch_length_s=task.epoch_length_s, filesystem=filesystem)
    read_done = time.perf_counter()
    levels = {} if isinstance(config, reference_mod.Config) else None
    scores, features = score_people(tables, members, task, config, levels=levels)
    del tables
    score_done = time.perf_counter()
    windows = int((scores["output"].astype(str) == scorer_mod.daily_output(1)).sum())
    rows = len(scores) + len(features)
    for table, frame in (("scores", scores), ("feature_scores", features)):
        frame = _with_run_id(frame, run_id if run_id is not None else _UNWRITTEN_ROUND)
        if run_id is not None:
            runs.write_score_part(root, run_id, table, part, frame, filesystem=filesystem)
        else:
            runs.encode_score_part(frame)
    done = time.perf_counter()
    return PartCost(part=int(part), people=len(members), windows=windows, rows=rows,
                    read_seconds=read_done - started, score_seconds=score_done - read_done,
                    write_seconds=done - score_done, cpu_seconds=time.process_time() - cpu,
                    peak_rss_bytes=runs.peak_rss_bytes(), levels=levels)


def default_workers() -> int:
    """The processes a stream round scores in without ``--workers``: the cores this machine lets it use, and no more
    than its memory holds at :data:`PROCESS_BYTES` each (``io.processes.default_workers``). A property of the
    machine, in no identity: a part's number is its place among the groups, whichever process scores it."""
    return processes.default_workers(per_worker_bytes=PROCESS_BYTES)


def score_parts(root: paths.StorePath, groups: t.Sequence[t.Sequence[str]], *, task: StreamTask,
                config: scorer_mod.ScorerConfig, run_id: str | None, filesystem=None, workers: int | None = None,
                progress: bool = True) -> t.Iterator[PartCost]:
    """:func:`score_part` for each of ``groups`` (part ``k`` is ``groups[k]``), in ``workers`` processes, a whole part
    to a process at a time; yield each part's cost as it completes, in any order.

    ``workers`` ``None`` is :func:`default_workers`; 1 (or one part) scores in this process. A part that raises
    stops the round: the parts not started are cancelled, the running ones finish, and the error is raised. A
    part's number is its place in ``groups``, so the parts a round writes do not depend on the order they complete
    in.
    """
    n_workers = max(1, int(workers if workers is not None else default_workers()))
    n_workers = min(n_workers, max(1, len(groups)))
    bar = tqdm(total=len(groups), desc="stream round", unit="shard", disable=not progress)
    try:
        if n_workers == 1:
            for part, members in enumerate(groups):
                cost = score_part(root, members, part, task=task, config=config, run_id=run_id,
                                  filesystem=filesystem)
                bar.update(1)
                yield cost
            return
        pool = concurrent.futures.ProcessPoolExecutor(max_workers=n_workers)
        try:
            futures = [pool.submit(score_part, root, list(members), part, task=task, config=config, run_id=run_id,
                                   filesystem=filesystem) for part, members in enumerate(groups)]
            for future in concurrent.futures.as_completed(futures):
                cost = future.result()
                bar.update(1)
                yield cost
        finally:
            pool.shutdown(wait=True, cancel_futures=True)
    finally:
        bar.close()


def score_round(root: paths.StorePath, run_id: str, *, task: StreamTask, config: scorer_mod.ScorerConfig,
                filesystem=None, workers: int | None = None, progress: bool = True,
                levels: dict | None = None) -> dict[str, int]:
    """Score one round's people and write its parts (module docstring); return ``{"scores": n, "feature_scores": n}``.

    Each canonical shard's people are one part, read, scored and written by one process (:func:`score_parts`), so
    the processes stay busy and the round holds at most ``workers`` shards in memory at once.

    Parameters
    ----------
    root : Path or str
    run_id : str
        The round being fitted (its marker held by ``fit.fit_round``).
    task : StreamTask
    config : scorer.ScorerConfig
        The setting's scorer configuration (``StreamModel.config``).
    workers : int, optional
        Processes the parts are scored in; ``None`` is :func:`default_workers`, 1 scores in this process.
    levels : dict, optional
        For a population comparator round, its parts' counts by cell level are added into it
        (``population_reference.merge_levels``).
    """
    groups = batches(root, task.people, epoch_length_s=task.epoch_length_s, filesystem=filesystem)
    for cost in score_parts(root, groups, task=task, config=config, run_id=run_id, filesystem=filesystem,
                            workers=workers, progress=progress):
        if levels is not None:
            reference_mod.merge_levels(levels, cost.levels)
    return {"scores": len(groups), "feature_scores": len(groups)}

