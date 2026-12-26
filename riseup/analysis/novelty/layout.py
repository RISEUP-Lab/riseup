"""A set of people's days laid out for the evaluation.

The evaluation reads three things about each person, all on one grid of the person's own calendar days
(:class:`alarms.DaySeries`, from their first stored window on):

- **the scores** a stream round stored (``daily.m1`` … ``z.m2``), with the burn-in windows and the noon valid
  days (``burn_in``: a row on every eligible window, and only there, ``models.schema.BURN_IN_OUTPUT``; a score on a
  day without one is refused), less the scores of the **dormant days** (``frozen`` 1), which no alarm policy and no
  reading may read as scored (``alarms.day_series`` withholds them, and refuses rows read without ``frozen``:
  :func:`read_rows` and :func:`from_rows` always read it), and the ``frozen`` and ``joined`` flags where asked, and,
  for a downstream grid holding a per-domain
  accumulator (``alarms.DOMAIN_POLICIES``), the round's ``domain.<d>`` outputs from its ``feature_scores``
  (:func:`outputs_for`, the domains its learner records, :func:`round_domains`);
- **the cold days**, the days cold for the participant (a state task's ``cold`` units): a mask on the grid,
  where an alarm is a false alarm, and every cold day counted, on the grid or not, since a cold day with
  no score stays in the false-alarm rate's denominator;
- **the starts**, one row per scored start (the task's hot units grouped by ``participant_id`` and
  ``start_key``), each with its **hot days** (:class:`HotDays`): the days of its hot units before its record,
  as dates, so a day the labels do not mark hot (a non-ready day inside the window) is never one of them.
  Beside them, the contiguous hit stretch the development diagnostics still read
  (``metrics.episodes.hit_stretches``: ``lo``, ``hi``);
- **the pairs** (:class:`Pairs`, :meth:`Layout.with_pairs`), where the caller places them: each scored start
  with one of its matched controls, the control's pseudo-episode the start's hot days on the control's record
  (the chance reference); and from them the cases' **linked groups**
  (:meth:`Layout.linked_groups`), the cases joined through a shared control, which the case draws resample as one;
- **the days learned**: the band of how long the detector had been learning when each day opens
  (:mod:`.within_person`), from the valid days and the record dates it was run with.

A :class:`Layout` holds them for one set of people (a task set, or the selection data), and
:meth:`Layout.take` copies it narrowed to some of them (the calibration runs its controls with a cold
day on the layout's own rows instead, ``alarms.run_policy``'s ``people``, copying nothing). Building one
reads nothing: :func:`build` takes the round's score rows and the task's units as frames; :func:`read_rows`
reads the rows of the people and outputs it needs from a complete stream round
(``models.io.runs.read_round_scores``: the ``scores`` table, and ``feature_scores`` only for the outputs it
holds), each table narrowed inside the read, and :func:`read_layout` lays them out.
"""

from __future__ import annotations

import dataclasses
import typing as t

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.sparse import csgraph

from riseup.analysis.metrics import episodes
from riseup.analysis.novelty import alarms, within_person
from riseup.models import schema as models_schema
from riseup.models.io import runs
from riseup.preprocessing import schema
from riseup.preprocessing.outcomes import splits

__all__ = [
    "DAILY_OUTPUTS",
    "FLAG_OUTPUTS",
    "PAIR_REFUSALS",
    "STATE_ROWS",
    "HotDays",
    "Layout",
    "Pairs",
    "build",
    "from_rows",
    "outputs_for",
    "read_layout",
    "read_rows",
    "round_domains",
    "starts_frame",
]

#: The daily scores a stream round stores, the alarm policies' inputs.
DAILY_OUTPUTS: tuple[str, ...] = ("daily.m1", "daily.m2", "z.m1", "z.m2")
#: The per-window flags the readings read beside them: the day joined the reference; the
#: detector was dormant after a record (``frozen``).
FLAG_OUTPUTS: tuple[str, ...] = ("frozen", "joined")
#: The rows every layout reads whatever is asked: ``burn_in`` (the valid days and the burn-in windows) and ``frozen``
#: (the dormant days, whose scores ``alarms.day_series`` withholds).
STATE_ROWS: tuple[str, ...] = (models_schema.BURN_IN_OUTPUT, alarms.DORMANT_OUTPUT)

_PID = schema.PARTICIPANT_ID_COLUMN
_SUBSET = splits.TASK_SET_COLUMN
_STARTS_COLUMNS = [_PID, models_schema.START_KEY, "anchor", "hot_pre", "hot_post", _SUBSET, "representative"]
#: Why a pair is left out when the pairs are placed (:meth:`Layout.with_pairs`), beside the matched sets refused
#: whole (``profiles.REFUSALS``): the control is not one of the layout's people; the control is not cold on every
#: day of the pseudo-episode (the case's hot days), which the matching guarantees, so a pair failing it is counted.
PAIR_REFUSALS: tuple[str, ...] = ("control_outside_layout", "control_not_cold")


def _days(values: pd.Series | np.ndarray) -> np.ndarray:
    return pd.DatetimeIndex(values).values.astype("datetime64[D]").astype("int64")


@dataclasses.dataclass(frozen=True)
class HotDays:
    """Each start's hot days (module docstring) as day numbers (days since 1970-01-01), a CSR pair over a layout's
    starts: start ``i``'s are ``days[indptr[i]:indptr[i + 1]]``, ascending, none repeated."""

    indptr: np.ndarray
    days: np.ndarray

    @property
    def counts(self) -> np.ndarray:
        """``(S,)`` int64: each start's number of hot days."""
        return np.diff(self.indptr)

    def of(self, i: int) -> np.ndarray:
        """Start ``i``'s hot days."""
        return self.days[self.indptr[i]:self.indptr[i + 1]]

    def one_run(self) -> np.ndarray:
        """``(S,)`` bool: whether each start's hot days are one run of consecutive days (a start with none or one is).

        A start whose detector stops being ready inside its hot window and is ready again later has several runs, one
        hot unit each (:func:`hot_days`). The random-alarm check gives every start the share of *d* consecutive days
        (``metrics.episodes.chance_random``), which overstates a split start's chance level in every case computed;
        ``analysis.novelty.measures`` counts such starts in its row's note (``measures.SPLIT_HOT_DAYS_NOTE``).
        """
        counts = self.counts
        held = counts > 0
        first = self.days[self.indptr[:-1][held]]
        last = self.days[self.indptr[1:][held] - 1]
        out = np.ones(len(counts), dtype=bool)
        out[held] = (last - first + 1) == counts[held]
        return out

    def item(self) -> np.ndarray:
        """``(len(days),)`` int64: the start each hot day belongs to."""
        return np.repeat(np.arange(len(self.indptr) - 1, dtype="int64"), self.counts)

    def take(self, keep: np.ndarray) -> HotDays:
        """The hot days of the starts ``keep`` marks (``(S,)`` bool), in order."""
        keep = np.asarray(keep, dtype=bool)
        counts = self.counts[keep]
        indptr = np.zeros(len(counts) + 1, dtype="int64")
        np.cumsum(counts, out=indptr[1:])
        return HotDays(indptr=indptr, days=self.days[np.repeat(keep, self.counts)])


@dataclasses.dataclass(frozen=True)
class Pairs:
    """The pairs of a layout's starts (module docstring): one row per scored start and matched control.

    The control's **pseudo-episode** is its start's hot days (:attr:`Layout.hot`) on the control's record, with no
    shift, one per pair, never merged with another pair's: two starts sharing a control give it two pseudo-episodes.
    A start without a pair (kept without a control) counts in the hit rate and not in the chance reference.

    Attributes
    ----------
    start : numpy.ndarray
        ``(Q,)`` int64: the pair's start, a row of :attr:`Layout.starts`.
    control : numpy.ndarray
        ``(Q,)`` int64: the control's row on the layout.
    set_id : numpy.ndarray
        ``(Q,)`` int64: the matched set the pair was read from.
    match_rule : numpy.ndarray
        ``(Q,)`` int64: the set's ``match_rule`` (0 primary, 1-3 the fallbacks), −1 where the file has none.
    refused : pandas.DataFrame
        ``reason``, ``n_pairs``, ``n_people`` (the controls), one row per :data:`PAIR_REFUSALS` reason: the
        placement's (:meth:`Layout.with_pairs`), not narrowed by :meth:`Layout.take`.
    refused_start, refused_reason : numpy.ndarray
        ``(K,)``: each pair left out, its start (a row of :attr:`Layout.starts`) and its reason (one of
        :data:`PAIR_REFUSALS`), so a narrowed layout keeps those of its own starts (``analysis.novelty.measures``'
        ``pairs_refused``: a start whose control was refused is left without one, and this says why).
    refused_control : numpy.ndarray
        ``(K,)`` int64: each of those pairs' control, its row on the layout, −1 where it is not one of its people.
    """

    start: np.ndarray
    control: np.ndarray
    set_id: np.ndarray
    match_rule: np.ndarray
    refused: pd.DataFrame
    refused_start: np.ndarray = dataclasses.field(default_factory=lambda: np.zeros(0, dtype="int64"))
    refused_reason: np.ndarray = dataclasses.field(default_factory=lambda: np.zeros(0, dtype=object))
    refused_control: np.ndarray = dataclasses.field(default_factory=lambda: np.zeros(0, dtype="int64"))

    def __len__(self) -> int:
        return len(self.start)

    def take(self, keep: np.ndarray) -> Pairs:
        """The pairs ``keep`` marks (``(Q,)`` bool)."""
        keep = np.asarray(keep, dtype=bool)
        return dataclasses.replace(self, start=self.start[keep], control=self.control[keep],
                                   set_id=self.set_id[keep], match_rule=self.match_rule[keep])


@dataclasses.dataclass(frozen=True)
class Layout:
    """One set of people's days (module docstring), one row per person.

    Attributes
    ----------
    series : alarms.DaySeries
        The daily scores on each person's grid, with the scorer's resets.
    flags : dict
        ``frozen`` and ``joined`` where asked: ``(P, T)`` float64, NaN where the window has none.
    cold : numpy.ndarray
        ``(P, T)`` bool: the person's cold days on the grid.
    cold_days : numpy.ndarray
        ``(P,)`` int64: every cold day of the person, on the grid or not.
    controls : numpy.ndarray
        ``(P,)`` bool: the person is representative: a control of the condition (the task spec's
        ``representative``, ``{"column": "<condition>_control", "values": ["control"]}``, a column of the split),
        whose cold days the false alarms are counted on.
    subset : numpy.ndarray
        ``(P,)`` object: the person's task set.
    starts : pandas.DataFrame
        One row per scored start: ``participant_id``, ``start_key``, ``anchor``, ``hot_pre``, ``hot_post``,
        ``task_set``, ``representative``, the stretch columns of ``metrics.episodes.hit_stretches``, and
        ``row`` (the person's row), ``lo``, ``hi`` (the hit stretch's grid columns, both in; ``hi < lo`` for an
        emptied stretch), ``late_lo``, ``late_hi``, ``anchor_col`` and ``n_hot`` (its hot days).
    cold_beyond : numpy.ndarray or None
        ``(K, 3)`` int64: the parts of the cold spans past the grid's last column, one row each, as (person's row,
        first column, last column), both in, columns on the person's grid; ``None`` for a layout that does not say
        (built by hand). Every other cold day off the grid lies before the person's first stored window. Read by the
        readings that place each cold day in time (``analysis.novelty.readings``).
    cold_before : numpy.ndarray or None
        The parts of the cold spans before the grid's first column, as :attr:`cold_beyond`'s, so their columns are
        negative; ``None`` likewise.
    hot : HotDays or None
        Each start's hot days, in :attr:`starts`' order (``None`` only for a layout built by hand without them).
    pairs : Pairs or None
        The starts' pairs, where placed (:meth:`with_pairs`); ``None`` otherwise.
    learned_band : numpy.ndarray or None
        ``(P, T + 1)`` int8: the band of days learned each day falls in (``within_person.LEARNED_BANDS``), the last
        column for every day past the grid; ``None`` only for a layout built by hand without it.
    """

    series: alarms.DaySeries
    flags: dict[str, np.ndarray]
    cold: np.ndarray
    cold_days: np.ndarray
    controls: np.ndarray
    subset: np.ndarray
    starts: pd.DataFrame
    cold_beyond: np.ndarray | None = None
    cold_before: np.ndarray | None = None
    hot: HotDays | None = None
    pairs: Pairs | None = None
    learned_band: np.ndarray | None = None

    @property
    def people(self) -> pd.Index:
        return self.series.people

    @property
    def n_people(self) -> int:
        return len(self.series.people)

    @property
    def has_start(self) -> np.ndarray:
        """``(P,)`` bool: the person holds a scored start (the intervals' strata)."""
        out = np.zeros(self.n_people, dtype=bool)
        out[self.starts["row"].to_numpy(dtype="int64")] = True
        return out

    @property
    def cases(self) -> np.ndarray:
        """``(P,)`` bool: the person holds a scored start (the cases of the set read)."""
        return self.has_start

    def linked_groups(self) -> np.ndarray:
        """``(P,)`` int64: each case's **linked group**, the unit the case draws resample; −1 for a person holding no
        scored start.

        The groups are the connected components of a graph of the layout's people, with an edge from each pair's case
        (the person holding its start) to its control (:attr:`pairs`). Two cases whose starts share a control are one
        group; so is a case who is the control of another's start, whose record then enters both the other's chance
        reference and their own hits (a cluster bootstrap resamples a person shared between two units with both);
        and so is a chain of either (A and B share D, B and C share E: A, B and C are one group). The edges are the
        pairs placed (:meth:`with_pairs`): one labelling's
        matched sets on the set read, so two labellings never link each other's cases, and a pair left out
        (:data:`PAIR_REFUSALS`) is not read and links nothing. A case none of whose starts shares a control, a start
        without one included, is a group of its own.

        A group is numbered by its case of smallest ``participant_id``: that id's rank among the cases' ids. With no
        control shared, each case's number is then its own id's rank, and a draw over the groups is the draw over
        the cases themselves (``analysis.bootstrap.cluster_weights`` orders the clusters the same way).
        """
        n = self.n_people
        case_rows = np.flatnonzero(self.has_start)
        out = np.full(n, -1, dtype="int64")
        if not case_rows.size:
            return out
        if self.pairs is not None and len(self.pairs):
            case_of_pair = self.starts["row"].to_numpy(dtype="int64")[self.pairs.start]
            graph = sparse.coo_matrix((np.ones(len(self.pairs)), (case_of_pair, self.pairs.control)), shape=(n, n))
            _, component = csgraph.connected_components(graph, directed=False)
        else:
            component = np.arange(n, dtype="int64")
        ids = np.asarray(self.people.astype(str))[case_rows]
        rank = np.empty(case_rows.size, dtype="int64")
        rank[np.argsort(ids, kind="stable")] = np.arange(case_rows.size)
        first = np.full(n, case_rows.size, dtype="int64")     # per component: its smallest case rank
        np.minimum.at(first, component[case_rows], rank)
        out[case_rows] = first[component[case_rows]]
        return out

    def take(self, keep: np.ndarray) -> Layout:
        """The layout of the people ``keep`` marks (``(P,)`` bool), their starts with their rows renumbered, and the
        pairs whose start and control are both kept."""
        keep = np.asarray(keep, dtype=bool)
        rows = np.flatnonzero(keep)
        new_row = np.full(self.n_people, -1, dtype="int64")
        new_row[rows] = np.arange(len(rows))
        series = alarms.DaySeries(people=self.series.people[rows], first_day=self.series.first_day[rows],
                                  values={k: v[rows] for k, v in self.series.values.items()},
                                  restart=self.series.restart[rows],
                                  valid=None if self.series.valid is None else self.series.valid[rows],
                                  dormant=None if self.series.dormant is None else self.series.dormant[rows])
        kept_starts = keep[self.starts["row"].to_numpy(dtype="int64")]
        starts = self.starts.loc[kept_starts].copy()
        starts["row"] = new_row[starts["row"].to_numpy(dtype="int64")]

        def spans_of(spans: np.ndarray | None) -> np.ndarray | None:
            if spans is None:
                return None
            spans = spans[keep[spans[:, 0]]].copy()
            spans[:, 0] = new_row[spans[:, 0]]
            return spans

        hot = None if self.hot is None else self.hot.take(kept_starts)
        pairs = self.pairs
        if pairs is not None:
            new_start = np.full(len(kept_starts), -1, dtype="int64")
            new_start[kept_starts] = np.arange(int(kept_starts.sum()))
            both = kept_starts[pairs.start] & keep[pairs.control]
            held = kept_starts[pairs.refused_start]
            refused_start, refused_reason = new_start[pairs.refused_start[held]], pairs.refused_reason[held]
            refused_control = pairs.refused_control[held]
            refused_control = np.where(refused_control >= 0, new_row[refused_control], -1)
            pairs = pairs.take(both)
            pairs = dataclasses.replace(pairs, start=new_start[pairs.start], control=new_row[pairs.control],
                                        refused_start=refused_start, refused_reason=refused_reason,
                                        refused_control=refused_control)
        return Layout(series=series, flags={k: v[rows] for k, v in self.flags.items()}, cold=self.cold[rows],
                      cold_days=self.cold_days[rows], controls=self.controls[rows], subset=self.subset[rows],
                      starts=starts.reset_index(drop=True), cold_beyond=spans_of(self.cold_beyond),
                      cold_before=spans_of(self.cold_before), hot=hot, pairs=pairs,
                      learned_band=None if self.learned_band is None else self.learned_band[rows])

    def with_starts(self, starts: pd.DataFrame, known: pd.DataFrame | None) -> Layout:
        """The same days with another set of starts (a reading's labelling): ``starts`` as
        :func:`starts_frame` gives them (``start`` and ``end``, each hot unit's span, where the frame has them); a
        start of someone outside the layout is refused. The pairs are dropped: they belong to the starts they were
        placed for."""
        placed, hot = _place_starts(starts, known, self.series)
        return dataclasses.replace(self, starts=placed, hot=hot, pairs=None)

    def with_pairs(self, episodes, units: pd.DataFrame) -> Layout:
        """The same layout with its starts' pairs (:class:`Pairs`) placed, from the matched sets read by
        ``profiles.match_episodes`` (its ``members``: each set's case, rank 0, and controls).

        A set's case is found among :attr:`starts` by person and anchor; a set whose case is not one of them is left
        out (the caller's ``match_episodes`` counts those it refused). A pair whose control is not one of the
        layout's people, or is not cold (``units``' cold spans, every one of the person's, on the grid or not) on
        every day of the pseudo-episode, is left out and counted in :attr:`Pairs.refused`.

        Parameters
        ----------
        episodes : profiles.Episodes
            The matched sets read (``analysis.novelty.profiles.match_episodes``).
        units : pandas.DataFrame
            The task's units of (at least) the controls: their ``cold`` spans.
        """
        return dataclasses.replace(self, pairs=_place_pairs(self, episodes, units))

    def start_windows(self) -> list[tuple[int, np.ndarray]]:
        """Each start's hot days as ``alarms.run_policy`` windows: ``(case row, its columns)``."""
        return _windows(self.starts["row"].to_numpy(dtype="int64"), self.hot, self.series.first_day,
                        np.arange(len(self.starts)))

    def pair_windows(self) -> list[tuple[int, np.ndarray]]:
        """Each pair's pseudo-episode as ``alarms.run_policy`` windows: ``(control row, its columns)``, the start's
        hot days on the control's grid."""
        if self.pairs is None:
            return []
        return _windows(self.pairs.control, self.hot, self.series.first_day, self.pairs.start)

    def in_alarm_on_hot(self, alarm: np.ndarray, *, rows: np.ndarray | None = None,
                        items: np.ndarray | None = None) -> np.ndarray:
        """``(len(items),)`` bool: each item in alarm on at least one hot day of its start (``items``, rows of
        :attr:`starts`; every start when ``None``), on the row ``rows`` gives (the start's own when ``None``: a hit;
        a control's: a chance hit). A day off the row's grid is not in alarm."""
        if items is None:
            items = np.arange(len(self.starts), dtype="int64")
        if rows is None:
            rows = self.starts["row"].to_numpy(dtype="int64")[items]
        return np.bincount(*_cells(self.hot, items, rows, self.series.first_day, alarm),
                           minlength=len(items)) > 0

    def hot_cells(self, items: np.ndarray, rows: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Every hot day of the starts ``items`` placed on the rows ``rows`` (one per item), on the grid only:
        ``(item position, row, column)``, each ``(N,)`` int64."""
        return _hot_cells(self.hot, items, rows, self.series.first_day, self.series.n_days)


def starts_frame(units: pd.DataFrame) -> pd.DataFrame:
    """The hot units of a state task's units (its ``hot`` rows), the columns the evaluation reads: one row per hot
    unit, ``start`` and ``end`` its span (a start may have several, one per run of its hot days)."""
    hot = units.loc[units["kind"].astype(str) == models_schema.STATE_HOT]
    return hot[[*_STARTS_COLUMNS, "start", "end"]].reset_index(drop=True)


def hot_days(starts: pd.DataFrame) -> tuple[pd.DataFrame, HotDays]:
    """The starts of hot units, one row per start, and each start's hot days (module docstring).

    A start is one ``(participant_id, start_key)``; its hot days are the union, over its rows, of the days from the
    row's ``start`` to its ``end`` or the day before its anchor (the record), whichever is earlier: no day from the
    record on is hot. A frame without ``start`` and ``end`` (one row per start) gives ``[anchor − hot_pre,
    anchor − 1]``. The rows kept are each start's first, in the order given.

    Examples
    --------
    A start recorded on 1 March 2023 whose hot unit runs from 1 December 2022 to 14 January 2023 (dormant from 15
    January): 45 hot days. A unit ``[anchor − 56, anchor + 7]``: the 56 days before the anchor.
    """
    frame = starts.reset_index(drop=True)
    key = frame[_PID].astype(str) + "\x00" + frame[models_schema.START_KEY].astype(str)
    code, _ = pd.factorize(key, sort=False)
    anchor = _days(frame["anchor"])
    if "start" in frame.columns and "end" in frame.columns:
        lo = _days(frame["start"])
        hi = np.minimum(_days(frame["end"]), anchor - 1)
    else:
        lo = anchor - frame["hot_pre"].astype("int64").to_numpy()
        hi = anchor - 1
    length = np.maximum(hi - lo + 1, 0)
    owner = np.repeat(code, length)
    offset = np.arange(int(length.sum()), dtype="int64") - np.repeat(np.cumsum(length) - length, length)
    days = np.repeat(lo, length) + offset
    order = np.lexsort((days, owner))
    owner, days = owner[order], days[order]
    keep = np.r_[True, (owner[1:] != owner[:-1]) | (days[1:] != days[:-1])] if len(days) else np.zeros(0, bool)
    owner, days = owner[keep], days[keep]
    n_starts = int(code.max()) + 1 if len(code) else 0
    indptr = np.zeros(n_starts + 1, dtype="int64")
    np.cumsum(np.bincount(owner, minlength=n_starts), out=indptr[1:])
    first = ~pd.Series(code).duplicated().to_numpy()
    return frame.loc[first].reset_index(drop=True), HotDays(indptr=indptr, days=days.astype("int64"))


def _place_starts(starts: pd.DataFrame, known: pd.DataFrame | None,
                  series: alarms.DaySeries) -> tuple[pd.DataFrame, HotDays]:
    per_start, hot = hot_days(starts)
    out = episodes.hit_stretches(per_start[_STARTS_COLUMNS], known)
    row = series.people.get_indexer(out[_PID].astype(str))
    if (row < 0).any():
        missing = sorted(set(out.loc[row < 0, _PID].astype(str)))
        raise ValueError(f"{len(missing)} start-holder(s) outside the layout's people, e.g. {missing[:3]}")
    first = series.first_day[row]
    out["row"] = row
    out["lo"] = _days(out["stretch_start"]) - first
    out["hi"] = _days(out["stretch_end"]) - first
    out["late_lo"] = _days(out["late_start"]) - first
    out["late_hi"] = _days(out["late_end"]) - first
    out["anchor_col"] = _days(out["anchor"]) - first
    out["n_hot"] = hot.counts
    return out, hot


def _hot_cells(hot: HotDays, items: np.ndarray, rows: np.ndarray, first_day: np.ndarray,
               n_days: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    items = np.asarray(items, dtype="int64")
    rows = np.asarray(rows, dtype="int64")
    counts = hot.counts[items]
    position = np.repeat(np.arange(len(items), dtype="int64"), counts)
    starts = np.repeat(hot.indptr[items], counts)
    offset = np.arange(int(counts.sum()), dtype="int64") - np.repeat(np.cumsum(counts) - counts, counts)
    row = np.repeat(rows, counts)
    col = hot.days[starts + offset] - first_day[row]
    on = (col >= 0) & (col < int(n_days))
    return position[on], row[on], col[on]


def _cells(hot: HotDays, items: np.ndarray, rows: np.ndarray, first_day: np.ndarray,
           alarm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``(item position, weight)`` for :func:`numpy.bincount`: each on-grid hot day of each item, weighted 1 when
    in alarm."""
    position, row, col = _hot_cells(hot, items, rows, first_day, alarm.shape[1])
    return position, alarm[row, col].astype("float64")


def _windows(rows: np.ndarray, hot: HotDays, first_day: np.ndarray, items: np.ndarray) -> list[tuple[int, np.ndarray]]:
    return [(int(r), hot.of(int(i)) - first_day[int(r)]) for r, i in zip(rows, items)]


def _place_pairs(layout: Layout, matched, units: pd.DataFrame) -> Pairs:
    """:meth:`Layout.with_pairs`: the pairs of ``matched`` (``profiles.Episodes``) on ``layout``."""
    eps = matched.episodes
    members = matched.members
    case_members = members.loc[members["rank"] == 0, ["set_id", "episode"]]
    control_members = members.loc[members["rank"] > 0, ["set_id", "episode"]]
    case_of = case_members.set_index("set_id")["episode"]
    ep_pid = eps[_PID].astype(str).to_numpy()
    ep_anchor = _days(eps["anchor"])
    set_ids = control_members["set_id"].to_numpy(dtype="int64")
    case_ep = case_of.reindex(set_ids).to_numpy()
    has_case = ~pd.isna(case_ep)
    set_ids = set_ids[has_case]
    case_ep = case_ep[has_case].astype("int64")
    ctrl_ep = control_members["episode"].to_numpy(dtype="int64")[has_case]
    # The case's start among the layout's starts, by person and anchor.
    starts = layout.starts
    start_key = pd.Series(np.arange(len(starts)), index=pd.MultiIndex.from_arrays(
        [starts[_PID].astype(str).to_numpy(), _days(starts["anchor"])]))
    start_key = start_key[~start_key.index.duplicated()]
    start = start_key.reindex(pd.MultiIndex.from_arrays([ep_pid[case_ep], ep_anchor[case_ep]])).to_numpy()
    found = ~pd.isna(start)
    set_ids, ctrl_ep, start = set_ids[found], ctrl_ep[found], start[found].astype("int64")
    control_pid = ep_pid[ctrl_ep]
    control = layout.people.get_indexer(control_pid).astype("int64")
    rules = getattr(matched, "match_rule", None)
    rule = (np.full(len(set_ids), -1, dtype="int64") if rules is None
            else rules.reindex(set_ids).fillna(-1).to_numpy(dtype="int64"))
    refused = []
    outside = control < 0
    refused.append({"reason": "control_outside_layout", "n_pairs": int(outside.sum()),
                    "n_people": int(len(set(control_pid[outside])))})
    inside = ~outside
    cold_ok = np.ones(len(control), dtype=bool)
    cold_ok[inside] = _cold_throughout(layout.hot, start[inside], control_pid[inside], units)
    bad = inside & ~cold_ok
    refused.append({"reason": "control_not_cold", "n_pairs": int(bad.sum()),
                    "n_people": int(len(set(control_pid[bad])))})
    keep = inside & cold_ok
    refused_start = np.concatenate([start[outside], start[bad]]).astype("int64")
    refused_reason = np.array(["control_outside_layout"] * int(outside.sum()) + ["control_not_cold"] * int(bad.sum()),
                              dtype=object)
    return Pairs(start=start[keep], control=control[keep], set_id=set_ids[keep], match_rule=rule[keep],
                 refused=pd.DataFrame(refused, columns=["reason", "n_pairs", "n_people"]),
                 refused_start=refused_start, refused_reason=refused_reason,
                 refused_control=np.concatenate([control[outside], control[bad]]).astype("int64"))


def _cold_throughout(hot: HotDays, items: np.ndarray, people: np.ndarray, units: pd.DataFrame) -> np.ndarray:
    """``(len(items),)`` bool: ``people[k]`` is cold (``units``' cold spans) on every hot day of start ``items[k]``."""
    cold = units.loc[units["kind"].astype(str) == models_schema.STATE_COLD]
    ids = pd.Index(sorted(set(cold[_PID].astype(str)) | set(np.asarray(people, dtype=str))))
    span_code = ids.get_indexer(cold[_PID].astype(str)).astype("int64")
    lo, hi = _days(cold["start"]), _days(cold["end"])
    scale = np.int64(1) << np.int64(32)
    order = np.argsort(span_code * scale + lo, kind="stable")
    span_code, lo, hi = span_code[order], lo[order], hi[order]
    keys = span_code * scale + lo
    counts = hot.counts[items]
    owner = np.repeat(np.arange(len(items), dtype="int64"), counts)
    offset = np.arange(int(counts.sum()), dtype="int64") - np.repeat(np.cumsum(counts) - counts, counts)
    day = hot.days[np.repeat(hot.indptr[items], counts) + offset]
    code = np.repeat(ids.get_indexer(np.asarray(people, dtype=str)).astype("int64"), counts)
    at = np.searchsorted(keys, code * scale + day, side="right") - 1
    ok = (at >= 0) & (span_code[np.maximum(at, 0)] == code) & (hi[np.maximum(at, 0)] >= day)
    return np.bincount(owner[~ok], minlength=len(items)) == 0


def build(scores: pd.DataFrame, units: pd.DataFrame, known: pd.DataFrame | None, *,
          outputs: t.Sequence[str] = DAILY_OUTPUTS, flags: t.Sequence[str] = (),
          people: t.Sequence[str] | None = None, keep: np.ndarray | None = None,
          records: pd.DataFrame | None = None) -> Layout:
    """A layout from a stream round's ``scores`` rows and a state task's units (module docstring).

    Parameters
    ----------
    scores : pandas.DataFrame
        ``participant_id``, ``date``, ``output``, ``value``: every output in ``outputs`` and ``flags``, ``burn_in``
        and ``frozen`` (:data:`STATE_ROWS`), for the people wanted (rows of anyone else are ignored).
    units : pandas.DataFrame
        The state task's units (``tasks.units.STATE_UNIT_COLUMNS``) of the people wanted.
    known : pandas.DataFrame or None
        The ``anchors`` events labelling's rows.
    outputs, flags : sequence of str
        The daily scores to lay out (with a domain policy, :func:`outputs_for`'s ``domain.<d>`` among them), and the
        flags (:data:`FLAG_OUTPUTS`).
    people : sequence of str, optional
        The people, in order; everyone in ``units`` when ``None``.
    keep : numpy.ndarray, optional
        ``(len(scores),)`` bool: the rows read (``alarms.day_series``); every row when ``None``.
    records : pandas.DataFrame, optional
        The ``anchors`` rows **the round was scored with**, which the days learned start again from
        (``within_person.days_learned``); ``known`` when ``None``. Given where ``known`` is another labelling's: a
        reading's starts move, what the detector learned does not.

    Raises
    ------
    ValueError
        ``domain.<d>`` outputs asked for, and the people's daily scores laid out with no value of any of them: a
        scored window always has a domain present, so the rows were read without ``feature_scores``
        (:func:`read_rows`), and every per-domain statistic would read as no evidence. Or a value of an output or a
        flag on a day with no ``burn_in`` row: a stream round writes one on every window it scores
        (``models.schema.BURN_IN_OUTPUT``), so the rows break the round's guarantee (or were read without
        ``burn_in``), and the valid days could not be told from them. Or rows read without ``frozen``
        (``alarms.day_series``).
    """
    if people is None:
        people = sorted(units[_PID].astype(str).unique())
    people = [str(p) for p in people]
    series = alarms.day_series(scores, [*outputs, *flags], people=people, keep=keep)
    _check_burn_in(series)
    domains = [o for o in outputs if o.startswith(models_schema.DOMAIN_PREFIX)]
    daily = series.values.get(models_schema.daily_output(1))
    if domains and daily is not None and np.isfinite(daily).any() \
            and not any(np.isfinite(series.values[d]).any() for d in domains):
        raise ValueError(f"the rows hold daily scores and none of {domains}: a scored window has a domain present, "
                         "so these rows were read without the round's feature_scores (layout.read_rows with "
                         "outputs_for's outputs)")
    flag_grids = {name: series.values.pop(name) for name in flags}
    n_people, n_days = series.restart.shape
    index = series.people
    pid = units[_PID].astype(str)

    cold_units = units.loc[units["kind"].astype(str) == models_schema.STATE_COLD]
    rows = index.get_indexer(cold_units[_PID].astype(str))
    lo = _days(cold_units["start"])
    hi = _days(cold_units["end"])
    cold_days = np.zeros(n_people, dtype="int64")
    np.add.at(cold_days, rows[rows >= 0], (hi - lo + 1)[rows >= 0])
    edges = np.zeros((n_people, n_days + 1), dtype="int64")
    here = rows >= 0
    c_lo = np.clip(lo[here] - series.first_day[rows[here]], 0, n_days)
    c_hi = np.clip(hi[here] - series.first_day[rows[here]] + 1, 0, n_days)
    keep = c_hi > c_lo
    np.add.at(edges, (rows[here][keep], c_lo[keep]), 1)
    np.add.at(edges, (rows[here][keep], c_hi[keep]), -1)
    cold = np.cumsum(edges, axis=1)[:, :n_days] > 0
    # The spans' parts off the grid, past its last column and before its first, kept as column ranges (no grid cell
    # holds them).
    first, last = lo[here] - series.first_day[rows[here]], hi[here] - series.first_day[rows[here]]
    past, early = last >= n_days, first < 0
    cold_beyond = np.column_stack([rows[here], np.maximum(first, n_days), last])[past].astype("int64").reshape(-1, 3)
    cold_before = np.column_stack([rows[here], first, np.minimum(last, -1)])[early].astype("int64").reshape(-1, 3)

    person = units.assign(_pid=pid).drop_duplicates("_pid").set_index("_pid").reindex(index)
    controls = person["representative"].fillna(False).astype(bool).to_numpy()
    subset = person[_SUBSET].astype(object).where(person[_SUBSET].notna(), None).to_numpy()
    starts, hot = _place_starts(starts_frame(units), known, series)
    return Layout(series=series, flags=flag_grids, cold=cold, cold_days=cold_days, controls=controls, subset=subset,
                  starts=starts, cold_beyond=cold_beyond, cold_before=cold_before, hot=hot,
                  learned_band=within_person.band_of(
                      within_person.days_learned(series, known if records is None else records)))


def _check_burn_in(series: alarms.DaySeries) -> None:
    """The ``burn_in`` guarantee (``models.schema.BURN_IN_OUTPUT``) on the rows laid out: no output or flag holds a
    value on a day with no ``burn_in`` row. Refuses, never repairs."""
    valid = series.valid
    for name, grid in series.values.items():
        held = np.isfinite(grid)
        stray = held if valid is None else held & ~valid
        if stray.any():
            raise ValueError(
                f"{int(stray.sum())} value(s) of {name} on {int(stray.any(axis=1).sum())} person(s)' days with no "
                f"{models_schema.BURN_IN_OUTPUT} row: a stream round writes {models_schema.BURN_IN_OUTPUT} on every "
                "eligible window it scores (models.schema.BURN_IN_OUTPUT), so these rows break its guarantee or were "
                f"read without {models_schema.BURN_IN_OUTPUT}")


def from_rows(rows: pd.DataFrame, units: pd.DataFrame, known: pd.DataFrame | None, *,
              outputs: t.Sequence[str] = DAILY_OUTPUTS, flags: t.Sequence[str] = (),
              people: t.Sequence[str] | None = None, records: pd.DataFrame | None = None) -> Layout:
    """:func:`build` over a stream round's rows already read (:func:`read_rows`, at least these outputs and people):
    the rows narrowed to ``outputs``, ``flags``, ``burn_in`` and ``frozen`` of ``people``, the rows
    :func:`read_layout` reads, so one read of a round serves every layout built from it. The narrowing is a mask over the rows (``build``'s
    ``keep``), never a copy of them."""
    if people is None:
        people = sorted(units[_PID].astype(str).unique())
    keep = (rows["output"].isin([*outputs, *flags, *STATE_ROWS]).to_numpy(dtype=bool)
            & rows[_PID].isin([str(p) for p in people]).to_numpy(dtype=bool))
    return build(rows, units, known, outputs=outputs, flags=flags, people=people, keep=keep, records=records)


def outputs_for(downstream, domains: t.Sequence[str]) -> tuple[str, ...]:
    """The scores a layout lays out for a downstream grid (``calibrate.Downstream``): :data:`DAILY_OUTPUTS`, and when
    the grid holds a per-domain accumulator (``alarms.DOMAIN_POLICIES``), each of ``domains``' ``domain.<d>`` output
    after them (the round's domains, :func:`round_domains`). A grid without one lays out :data:`DAILY_OUTPUTS` alone,
    whatever ``domains`` holds.

    Raises
    ------
    ValueError
        A grid with a domain policy and a round with fewer domains than the policy sums (``alarms.check_domains``).
    """
    policies = [p for p in downstream.policies if p.per_domain]
    if not policies:
        return DAILY_OUTPUTS
    for policy in policies:
        alarms.check_domains(policy, len(domains))
    return (*DAILY_OUTPUTS, *(models_schema.domain_output(d) for d in domains))


def round_domains(base, run_id: str, *, filesystem=None) -> tuple[str, ...]:
    """A stream round's domains, in its order, as its learner records them (the round's manifest's spec, its
    ``inputs``: ``models.novelty.experiment.stream_inputs``).

    Raises
    ------
    FileNotFoundError
        The round has no manifest.
    ValueError
        A manifest whose inputs are not one stream source naming its domains.
    """
    manifest = runs.read_manifest(runs.run_dir(base, run_id), filesystem=filesystem)
    if manifest is None:
        raise FileNotFoundError(f"no round {run_id} under {runs.runs_dir(base)}")
    inputs = (manifest.get("spec") or {}).get("inputs")
    if not isinstance(inputs, list) or len(inputs) != 1 or not isinstance(inputs[0], dict) \
            or not isinstance(inputs[0].get("domains"), list):
        raise ValueError(f"round {run_id}: its learner's inputs are not one stream source naming its domains "
                         f"(models.novelty.experiment.stream_inputs), got {inputs!r}")
    return tuple(str(name) for name, _ in inputs[0]["domains"])


def read_rows(base, run_id: str, *, outputs: t.Sequence[str], people: t.Sequence[str] | None = None,
              filesystem=None) -> pd.DataFrame:
    """A complete stream round's rows of ``outputs`` for ``people`` (every person when ``None``), one long frame of
    ``participant_id``, ``date``, ``output``, ``value`` (``participant_id`` and ``output`` categorical): the outputs of
    its ``scores`` table (``models.schema.SCORE_OUTPUTS``) read from it, every other one (a ``domain.<d>``)
    from its ``feature_scores``, which is read only when one is asked for. Each table is narrowed to the outputs
    and people inside the parquet read (``models.io.runs.read_round_scores``). :data:`STATE_ROWS` (``burn_in`` and
    ``frozen``) are always read beside them, asked for or not: a layout cannot be built without them."""
    from pandas.api.types import union_categoricals

    outputs = [*outputs, *(o for o in STATE_ROWS if o not in outputs)]
    in_scores = [o for o in outputs if o in models_schema.SCORE_OUTPUTS]
    in_features = [o for o in outputs if o not in models_schema.SCORE_OUTPUTS]
    rows = runs.read_round_scores(base, run_id, "scores", outputs=in_scores, participants=people,
                                  filesystem=filesystem)
    if not in_features:
        return rows
    extra = runs.read_round_scores(base, run_id, "feature_scores", outputs=in_features, participants=people,
                                   filesystem=filesystem)
    return pd.DataFrame({
        _PID: union_categoricals([rows[_PID], extra[_PID]]),
        "date": np.concatenate([rows["date"].to_numpy(), extra["date"].to_numpy()]),
        "output": union_categoricals([rows["output"], extra["output"]]),
        "value": np.concatenate([rows["value"].to_numpy(), extra["value"].to_numpy()])})


def read_layout(base, run_id: str, units: pd.DataFrame, known: pd.DataFrame | None, *,
                outputs: t.Sequence[str] = DAILY_OUTPUTS, flags: t.Sequence[str] = (),
                people: t.Sequence[str] | None = None, filesystem=None) -> Layout:
    """:func:`from_rows` over a complete stream round's rows (:func:`read_rows`), reading only the people and outputs
    asked."""
    if people is None:
        people = sorted(units[_PID].astype(str).unique())
    scores = read_rows(base, run_id, outputs=[*outputs, *flags], people=people,
                       filesystem=filesystem)
    return from_rows(scores, units, known, outputs=outputs, flags=flags, people=people)
