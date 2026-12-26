"""Whom a common-mode term or a population comparator is measured on, and their days.

A per-person detector scores the split's ``pretrain_held_out`` people on their own past. Two things it reads are
measured on **other** people: the common-mode term (``models.novelty.common_mode``), what everyone shows on a
calendar date, and the population comparator, what a person's peers look like on that date. Both are measured
on the **peers**: the people of the split's sets a state task never scores (:data:`PEER_SETS`, every set but
``pretrain_held_out``), of whom only the wearable days and the participants columns a spec names are read -- never a
label. This module is the one reader of them, for both consumers:

- :func:`plan`: whom a fit reads -- the sets' people the ``epochs`` store holds, grouped by the shard holding them
  (one read per shard), every shard holding a peer or an evenly spaced sample of them
  (``common_mode.sample_shards``' rule);
- :func:`price`: the bytes of that read, from parquet footers, so the read is refused above the byte budget before it
  starts (``io/budget``);
- :func:`read`: their eligible windows' day features (``windowing/stream``, ``windowing/features/day``), one row per
  window, pooled in date order (:class:`PeerDays`);
- :func:`covariates`: the participants columns a spec names, one value per person (a stratum or a cell is a property
  of the person, so two distinct values for one person are refused); a label column is refused by name;
- :func:`cut_points` and :func:`band_of`: the one rule for a quantile band, the common-mode term's strata and the
  population comparator's quantile cells. A value equal to a cut point goes to the upper band; tied cut points leave a
  band empty, which the consumers count.
  Defined in ``riseup.preprocessing.tables.bands`` (the matching of a study's controls bands people by the same rule)
  and re-exported here;
- :func:`split_cut_points` and :func:`cuts_in_force`: where a banded column's cut points come from. By default the
  bands are the quantiles of the values of the people read. A spec's ``"cuts": "split"`` (:data:`CUTS_FROM_SPLIT`)
  takes the cut points the split's freeze record holds in place of them
  (``outcomes.split_files.recorded_cut_points``), so that the peers are banded as the study banded people when it drew
  the split: matched its controls, say. A record that does not hold them is refused, never replaced by a cut made here.

It names no cohort and no column: which sets, which columns and how many bands come from the experiment spec.
Nothing here writes.

**Memory**. A cohort's peers' days are held whole, since a term is fitted through the dates in
calendar order across every peer: four bytes (a float32) per peer, eligible window and feature, gigabytes for a
large cohort, plus the person and day numbers. :func:`read` runs at most ``workers`` shard readers at once, each
returning only its rows; the parent fills arrays allocated once from the parts' row counts (no concatenated copy),
then sorts them by one argsort applied column by column, so its peak is about the table plus one column.
"""

from __future__ import annotations

import concurrent.futures
import dataclasses
import typing as t

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from riseup.preprocessing import schema
from riseup.preprocessing.io import canonical, paths, processes
from riseup.preprocessing.outcomes import split_files
from riseup.preprocessing.outcomes import splits as split_rules
from riseup.preprocessing.tables.bands import band_of, cut_points
from riseup.preprocessing.windowing import stream
from riseup.preprocessing.windowing.features import day as day_features

__all__ = [
    "CUTS_FROM_PEERS",
    "CUTS_FROM_SPLIT",
    "PEER_SETS",
    "READ_TABLES",
    "REFUSED_COLUMNS",
    "PeerDays",
    "PeerPlan",
    "band_of",
    "check_cuts",
    "check_sets",
    "covariates",
    "covariates_fingerprint",
    "cut_points",
    "cuts_from",
    "cuts_in_force",
    "hashed_cut_points",
    "plan",
    "price",
    "read",
    "split_cut_points",
]

#: The split's sets a state task never scores (``outcomes.splits.PRETRAIN_SETS`` but ``pretrain_held_out``): whom a
#: term or a comparator may be measured on.
PEER_SETS: tuple[str, ...] = tuple(s for s in split_rules.PRETRAIN_SETS if s != split_rules.PRETRAIN_HELD_OUT)

#: The canonical tables :func:`read` reads: a peer's eligible windows need its hours and its nights, as a stream
#: round's do (``rounds.READS``); never ``daily``, whose valid days are calendar days.
READ_TABLES: tuple[str, ...] = ("epochs", "intervals")

#: The participants columns :func:`covariates` refuses, by name: the label span and state (``schema``), so no label of
#: a peer is read through the back door of a covariate, and the value a session-mode label file carries.
REFUSED_COLUMNS: tuple[str, ...] = (*schema.LABEL_SPAN_COLUMNS, schema.LABEL_STATE_COLUMN, schema.LABEL_VALUE_COLUMN)

#: Where a banded column's cut points come from (:func:`cuts_from`): the quantiles of the values of the people read,
#: which a spec asks for by saying nothing, or the split's freeze record, by ``"cuts": "split"``.
CUTS_FROM_PEERS: str = "peers"
CUTS_FROM_SPLIT: str = "split"

_PID = schema.PARTICIPANT_ID_COLUMN


def check_sets(value: t.Any) -> list[str]:
    """``value`` as the sets a term or a comparator reads: distinct names of :data:`PEER_SETS`, in its order.

    Raises
    ------
    ValueError
        Not a non-empty list of names, a name outside :data:`PEER_SETS` (``pretrain_held_out`` above all: the people a
        state task scores), or a name twice.
    """
    if not isinstance(value, (list, tuple)) or not value or not all(isinstance(v, str) for v in value):
        raise ValueError(f"the peers are a non-empty list of the split's sets {list(PEER_SETS)}, got {value!r}")
    unknown = sorted(set(value) - set(PEER_SETS))
    if unknown:
        raise ValueError(f"the peers are drawn from {list(PEER_SETS)}, the sets a state task never scores, not "
                         f"{unknown}")
    if len(set(value)) != len(value):
        raise ValueError(f"the peers' sets are distinct, got {list(value)}")
    return [s for s in PEER_SETS if s in value]


@dataclasses.dataclass(frozen=True)
class PeerPlan:
    """Whom a fit reads (:func:`plan`).

    Attributes
    ----------
    sets : tuple of str
        The split's sets read (:func:`check_sets`).
    people : tuple of str
        Sorted: the sets' people the ``epochs`` store holds, in the shards read.
    groups : tuple of tuple of str
        The people per ``epochs`` shard read, in shard order, each sorted; one group for a single-file store.
    shards : tuple of int or None
        The shards read; ``None`` for a single-file store.
    n_shards_available : int or None
        The shards holding a peer; ``None`` for a single-file store.
    """

    sets: tuple[str, ...]
    people: tuple[str, ...]
    groups: tuple[tuple[str, ...], ...]
    shards: tuple[int, ...] | None
    n_shards_available: int | None


def plan(root: paths.StorePath, *, split: str, sets: t.Any, epoch_length_s: int, sample_shards: int | None = None,
         seed: int | None = None, filesystem=None) -> PeerPlan:
    """Whom a fit reads: the frozen split's ``sets`` people the ``epochs`` store holds, by shard (module docstring).

    ``sample_shards`` ``None`` reads every shard holding a peer; an integer reads that many of them, evenly spaced in
    shard order from the phase ``seed`` draws (``common_mode.sample_shards``), or every one when the store
    holds fewer. A single-file store has no shard index: its ``participant_id`` column tells whom it holds
    (``canonical.cohort_participants``), and it is one group. Reads the split, the shard index and, for a single-file
    store, one column; no epoch row.

    Raises
    ------
    ValueError
        ``sets`` not :func:`check_sets`'s form, or ``seed`` given without ``sample_shards`` or the reverse.
    """
    from riseup.models.novelty import common_mode

    chosen = tuple(check_sets(sets))
    if (sample_shards is None) != (seed is None):
        raise ValueError(f"a sample of shards takes a seed and every shard none: sample_shards {sample_shards!r} with "
                         f"seed {seed!r}")
    if sample_shards is not None and (isinstance(sample_shards, bool) or not isinstance(sample_shards, int)
                                      or sample_shards < 1):
        raise ValueError(f"sample_shards is a positive whole number or None, got {sample_shards!r}")
    parts = split_files.read_frozen_split(root, split, filesystem=filesystem).parts
    members = sorted({str(p) for s in chosen for p in (parts.get(s) or [])})
    index = canonical.read_shard_index(root, "epochs", epoch_length_s=epoch_length_s, filesystem=filesystem)
    if index is None:
        held = set(canonical.cohort_participants(root, "epochs", epoch_length_s=epoch_length_s,
                                                 filesystem=filesystem)[_PID].astype(str))
        people = tuple(p for p in members if p in held)
        return PeerPlan(sets=chosen, people=people, groups=(people,) if people else (), shards=None,
                        n_shards_available=None)
    mine = set(members)
    holding = index.loc[index[_PID].astype(str).isin(mine)]
    available = sorted({int(s) for s in holding["shard_idx"]})
    if sample_shards is None:
        shards = available
    else:
        shards = list(common_mode.sample_shards(index, members, n=int(sample_shards), seed=int(seed)))
    read_rows = holding.loc[holding["shard_idx"].astype(int).isin(shards)]
    groups = tuple(tuple(sorted(g[_PID].astype(str))) for _, g in read_rows.groupby("shard_idx", sort=True))
    return PeerPlan(sets=chosen, people=tuple(sorted(p for g in groups for p in g)), groups=groups,
                    shards=tuple(int(s) for s in shards), n_shards_available=len(available))


def price(root: paths.StorePath, plan_: PeerPlan, *, epoch_length_s: int, filesystem=None) -> int | None:
    """The bytes :func:`read` reads for ``plan_``: the columns a stream round reads of :data:`READ_TABLES`
    (``rounds.READS``), of the shards holding the plan's people, from parquet footers (``rounds.price``, the one
    pricing rule); ``None`` when a table could not be priced."""
    from riseup.models.novelty import rounds

    per_table = rounds.price(root, plan_.people, epoch_length_s=epoch_length_s, filesystem=filesystem)
    held = [per_table[table] for table in READ_TABLES]
    return None if any(v is None for v in held) else int(sum(held))


# --- the peers' days -------------------------------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class PeerDays:
    """The peers' eligible windows (:func:`read`): one row per eligible window (``StreamDays.scored``), sorted by
    ``(day, person)``.

    Attributes
    ----------
    people : tuple of str
        The people with a row, sorted.
    person : numpy.ndarray
        ``int32``, an index into ``people``, per row.
    day : numpy.ndarray
        ``int32``, the window's date D as days since 1970-01-01, per row.
    values : numpy.ndarray
        ``float32``, ``(rows, len(features))``, column-major (each feature's column contiguous); NaN where the window
        has no value.
    features : tuple of str
        The columns of ``values``.
    """

    people: tuple[str, ...]
    person: np.ndarray
    day: np.ndarray
    values: np.ndarray
    features: tuple[str, ...]

    def __len__(self) -> int:
        return int(len(self.day))

    def column(self, name: str) -> np.ndarray:
        """One feature's values, a view (contiguous: ``values`` is column-major).

        Raises
        ------
        KeyError
            A feature this read does not hold.
        """
        if name not in self.features:
            raise KeyError(f"the peers' days hold {list(self.features)}, not {name!r}")
        return self.values[:, self.features.index(name)]


def _check_features(features: t.Sequence[str]) -> tuple[str, ...]:
    features = tuple(features)
    unknown = [f for f in features if f not in day_features.ALL_FEATURES]
    if unknown or len(set(features)) != len(features) or not features:
        raise ValueError(f"the peers' features are distinct names of {list(day_features.ALL_FEATURES)}, got "
                         f"{list(features)}")
    return features


def _read_group(root, members: list[str], *, unit: t.Mapping[str, int], day: t.Mapping[str, t.Any],
                features: tuple[str, ...], filesystem) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray]:
    """One shard's peers, read once (``epochs`` and ``intervals`` only): ``(people with a row, their local index per
    row, day numbers, values)``, the rows in person order. Every feature is computed (``day_features.ALL_FEATURES``)
    and ``features`` kept, so a subset holds the same values as the whole."""
    from riseup.models.novelty import rounds

    tables = {}
    for table in READ_TABLES:
        tables[table] = canonical.read_canonical_tables(
            root, tables=[table], epoch_length_s=int(unit["epoch_length_s"]) if table == "epochs" else None,
            participant_ids=members, require_complete=True, filesystem=filesystem, progress=False,
            columns=[c for c in rounds.READS[table] if c != _PID])[table]
    epochs, nights = (rounds._groups(tables[name]) for name in READ_TABLES)
    del tables
    keep = [day_features.ALL_FEATURES.index(f) for f in features]
    people, local, numbers, values = [], [], [], []
    for person in members:
        rows = epochs.get(person)
        if rows is None or rows.empty:
            continue
        days = stream.stream_windows(rows, nights.get(person), day_start_hour=int(unit["day_start_hour"]),
                                     min_worn_hours=int(unit["min_worn_hours"]),
                                     epoch_length_s=int(unit["epoch_length_s"]))
        frame = day_features.day_features(days, max_signal_value=day["max_signal_value"],
                                          hourly_wear_rule=day["hourly_wear_rule"],
                                          features=day_features.ALL_FEATURES)
        eligible = np.asarray(days.scored, dtype=bool)
        if not eligible.any():
            continue
        local.append(np.full(int(eligible.sum()), len(people), dtype="int32"))
        people.append(person)
        numbers.append(days.dates.values.astype("datetime64[D]").astype("int64")[eligible].astype("int32"))
        values.append(frame.to_numpy(dtype="float64")[eligible][:, keep].astype("float32"))
    if not people:
        return [], np.zeros(0, "int32"), np.zeros(0, "int32"), np.zeros((0, len(features)), "float32")
    return people, np.concatenate(local), np.concatenate(numbers), np.concatenate(values)


def read(root: paths.StorePath, plan_: PeerPlan, *, unit: t.Mapping[str, int], day: t.Mapping[str, t.Any],
         features: t.Sequence[str] = day_features.ALL_FEATURES, workers: int | None = None, filesystem=None,
         progress: bool = True) -> PeerDays:
    """The peers' eligible windows and their day features (:class:`PeerDays`; module docstring).

    One shard group to a process, at most ``workers`` at once: ``windowing.stream.stream_windows`` (``unit``'s
    ``day_start_hour``, ``min_worn_hours`` and ``epoch_length_s``) and ``day_features.day_features`` (the
    experiment's ``day`` block: ``max_signal_value``, ``hourly_wear_rule``), every feature computed and ``features``
    kept; the parts pooled in date order. Reads ``epochs`` and ``intervals`` only; writes nothing.

    Parameters
    ----------
    root : Path or str
    plan_ : PeerPlan
        :func:`plan`'s.
    unit : mapping
        ``epoch_length_s``, ``day_start_hour``, ``min_worn_hours``: the task's streamed day.
    day : mapping
        The experiment's ``day`` block.
    features : sequence of str
        The columns kept, distinct names of ``day_features.ALL_FEATURES``; all of them by default.
    workers : int, optional
        Shard readers at once; ``None`` is ``io.processes.default_workers`` by the cores alone (no memory a reader
        holds is measured), 1 reads in this process.

    Raises
    ------
    ValueError
        A feature outside ``day_features.ALL_FEATURES``, or one twice.
    """
    features = _check_features(features)
    groups = [list(g) for g in plan_.groups if g]
    n_workers = max(1, min(int(workers if workers is not None else processes.default_workers()), max(1, len(groups))))
    kwargs = {"unit": dict(unit), "day": dict(day), "features": features, "filesystem": filesystem}
    parts: dict[int, tuple] = {}
    bar = tqdm(total=len(groups), desc="peers' days", unit="shard", disable=not progress)
    try:
        if n_workers == 1:
            for k, members in enumerate(groups):
                parts[k] = _read_group(root, members, **kwargs)
                bar.update(1)
        else:
            with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as pool:
                futures = {pool.submit(_read_group, root, members, **kwargs): k for k, members in enumerate(groups)}
                for future in concurrent.futures.as_completed(futures):
                    parts[futures[future]] = future.result()
                    bar.update(1)
    finally:
        bar.close()
    return _pool(parts, features)


def _pool(parts: dict[int, tuple], features: tuple[str, ...]) -> PeerDays:
    """The parts in one table sorted by ``(day, person)``: arrays allocated once from the parts' row counts and filled
    part by part (each part freed once copied), then one argsort applied column by column."""
    people = tuple(sorted(p for k in parts for p in parts[k][0]))
    position = {p: i for i, p in enumerate(people)}
    n_rows = int(sum(len(parts[k][2]) for k in parts))
    person = np.empty(n_rows, dtype="int32")
    day_numbers = np.empty(n_rows, dtype="int32")
    values = np.empty((n_rows, len(features)), dtype="float32", order="F")
    at = 0
    for k in sorted(parts):
        names, local, numbers, block = parts.pop(k)
        n = len(numbers)
        mapping = np.array([position[p] for p in names], dtype="int32")
        person[at:at + n] = mapping[local] if n else local
        day_numbers[at:at + n] = numbers
        values[at:at + n] = block
        at += n
        del names, local, numbers, block
    order = np.lexsort((person, day_numbers))
    person = person[order]
    day_numbers = day_numbers[order]
    for j in range(values.shape[1]):
        values[:, j] = values[order, j]
    return PeerDays(people=people, person=person, day=day_numbers, values=values, features=features)


# --- the peers' covariates and bands ---------------------------------------------------------------------------------


def _nullable(series: pd.Series) -> pd.Series:
    """A column in a dtype that holds a missing value: an integer column as ``Int64``, a boolean one as ``boolean``,
    every other as it is (a float's missing value is NaN, pandas' NA for floats)."""
    if pd.api.types.is_bool_dtype(series.dtype) and not isinstance(series.dtype, pd.BooleanDtype):
        return series.astype("boolean")
    if pd.api.types.is_integer_dtype(series.dtype) and not isinstance(series.dtype, pd.api.extensions.ExtensionDtype):
        return series.astype("Int64")
    return series


def covariates(root: paths.StorePath, people: t.Sequence[str], columns: t.Sequence[str], *,
               numeric: t.Sequence[str] = (), filesystem=None) -> pd.DataFrame:
    """The participants columns ``columns`` for ``people``: one row per person, in ``people``'s order.

    ``participant_id`` (``string``) and each column as ``tables/participants.read_participants`` gives it, an integer
    or boolean column in its nullable form so it can hold a missing value; missing (``<NA>``, NaN for a float) where
    the person has no row or only nulls. A person's rows may be several (a long file): their non-null values must
    agree, since a stratum or a cell is a property of the person.

    Parameters
    ----------
    numeric : sequence of str
        Columns of ``columns`` that must be numbers (not booleans, dates or text): what a quantile band
        (:func:`cut_points`) or an age reads.

    Raises
    ------
    ValueError
        A label column (:data:`REFUSED_COLUMNS`), a column the file does not hold, a ``numeric`` column that is not a
        number, or a column whose rows hold two distinct non-null values for some of ``people`` (naming the count).
    """
    from riseup.preprocessing.tables import participants as participants_table

    columns = list(columns)
    refused = [c for c in columns if c in REFUSED_COLUMNS]
    if refused:
        raise ValueError(f"the peers' covariates read no label: {refused} are label columns ({list(REFUSED_COLUMNS)})")
    outside = sorted(set(numeric) - set(columns))
    if outside:
        raise ValueError(f"numeric names columns read here, not {outside}")
    frame = participants_table.read_participants(root, filesystem=filesystem)
    for column in columns:
        if column not in frame.columns:
            raise ValueError(f"the participants file has no column {column!r}")
    wanted = [str(p) for p in people]
    ids = frame[_PID].astype(str).to_numpy()
    among = np.isin(ids, np.array(wanted, dtype=object))
    out = pd.DataFrame({_PID: pd.array(wanted, dtype="string")})
    for column in columns:
        dtype = frame[column].dtype
        if column in numeric and (not pd.api.types.is_numeric_dtype(dtype) or pd.api.types.is_bool_dtype(dtype)):
            raise ValueError(f"participants column {column!r} is read for a number, and it holds {dtype}")
        source = _nullable(frame[column])
        mask = among & source.notna().to_numpy()
        held = pd.DataFrame({_PID: ids[mask], column: source[mask].to_numpy()}).astype({column: source.dtype})
        distinct = held.drop_duplicates().groupby(_PID, sort=False)[column].size()
        conflicting = int((distinct > 1).sum())
        if conflicting:
            raise ValueError(f"participants column {column!r}: the rows of {conflicting} people hold two distinct "
                             "values; a stratum or a cell is a property of the person")
        first = held.drop_duplicates(_PID).set_index(_PID)[column]
        out[column] = first.reindex(wanted).reset_index(drop=True)
    return out


def covariates_fingerprint(root: paths.StorePath, columns: t.Sequence[str], *, filesystem=None) -> str:
    """The participants file's content over ``participant_id`` and ``columns``, every row
    (``tables/participants.columns_fingerprint``): what a term's strata or a comparator's cells hash about the file, so
    a changed value is a new table."""
    from riseup.preprocessing.tables import participants as participants_table

    frame = participants_table.read_participants(root, filesystem=filesystem)
    return participants_table.columns_fingerprint(frame, [_PID, *columns], {"columns": list(columns)})


def check_cuts(value: t.Any, *, field: str) -> str:
    """A banded column's optional ``cuts``, checked: :data:`CUTS_FROM_SPLIT` is its one value, since a spec that wants
    the peers' own quantiles leaves the key out. The one rule for the common-mode term's strata and the population
    comparator's ``quantiles`` cells; ``field`` names the field in the error.

    Raises
    ------
    ValueError
        Any other value.
    """
    if value != CUTS_FROM_SPLIT:
        raise ValueError(f"{field} is {CUTS_FROM_SPLIT!r} (the cut points the split's freeze record holds), or left "
                         f"out for the peers' own quantiles, got {value!r}")
    return CUTS_FROM_SPLIT


def cuts_from(banded: t.Mapping[str, t.Any]) -> str:
    """Where the cut points of a banded column (``{"column": ..., "groups": ..., "cuts"?: "split"}``) come from:
    :data:`CUTS_FROM_SPLIT` or :data:`CUTS_FROM_PEERS`."""
    return CUTS_FROM_SPLIT if banded.get("cuts") == CUTS_FROM_SPLIT else CUTS_FROM_PEERS


def split_cut_points(root: paths.StorePath, *, split: str, banded: t.Iterable[t.Mapping[str, t.Any]],
                     filesystem=None) -> dict[str, list[float]] | None:
    """The cut points the split's freeze record holds for each column of ``banded`` that asks for them
    (:func:`cuts_from`), by column; ``None``, reading nothing, where none does.

    Raises
    ------
    ValueError
        The split has no freeze record, its provenance holds no such cut points, or their number is not the bands
        asked for (``split_files.read_frozen_split``, ``split_files.recorded_cut_points``).
    """
    asked = [b for b in banded if cuts_from(b) == CUTS_FROM_SPLIT]
    if not asked:
        return None
    frozen = split_files.read_frozen_split(root, split, filesystem=filesystem)
    return {b["column"]: list(split_files.recorded_cut_points(frozen, b["column"], groups=int(b["groups"])))
            for b in asked}


def hashed_cut_points(banded: t.Iterable[t.Mapping[str, t.Any]],
                      cut_points_of_split: t.Mapping[str, t.Sequence[float]] | None) -> dict[str, t.Any]:
    """What a term's or a comparator's identity holds of the split's cut points: ``{"split_cut_points": {<column>:
    [...]}}``, the values themselves, since a split's id hashes who is in which set and nothing of its provenance; an
    empty mapping where no column asks for them, so an identity without them is the one it was.

    Raises
    ------
    ValueError
        Cut points missing for a column that asks for them, or given for one that does not: the id would not say what
        banded the people, or would hash what nothing reads.
    """
    asked = {b["column"] for b in banded if cuts_from(b) == CUTS_FROM_SPLIT}
    given = dict(cut_points_of_split or {})
    if asked != set(given):
        raise ValueError(f"the identity hashes the split's cut points of the columns banded by them, {sorted(asked)}, "
                         f"and was given those of {sorted(given)}")
    return {"split_cut_points": {c: [float(v) for v in given[c]] for c in sorted(given)}} if given else {}


def cuts_in_force(banded: t.Mapping[str, t.Any], values: np.ndarray,
                  cut_points_of_split: t.Mapping[str, t.Sequence[float]] | None) -> np.ndarray:
    """The cut points a banded column's people are banded at: the split's (:func:`split_cut_points`) where ``banded``
    asks for them, else the quantiles of ``values``, the people's own (:func:`cut_points`). The one place the two part.

    Raises
    ------
    ValueError
        The split's cut points asked for and not given (they are never replaced by the values' own), or no value to
        band.
    """
    column, groups = banded["column"], int(banded["groups"])
    if cuts_from(banded) == CUTS_FROM_PEERS:
        return cut_points(values, groups)
    if column not in (cut_points_of_split or {}):
        raise ValueError(f"{column!r} is banded at the split's cut points, and they were not given")
    if np.isnan(np.asarray(values, dtype="float64")).all():
        raise ValueError(f"no value of {column!r} to band: every value is missing")
    return np.asarray(cut_points_of_split[column], dtype="float64")
