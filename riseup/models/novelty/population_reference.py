"""The population comparator: a person's day against other people's same day.

A per-person detector (:mod:`.scorer`) ranks each statistic of a day -- every feature's value, every domain's raw
score, the daily score -- within the person's own history. The **comparator** ranks the same statistics against
**other people on the same date**: the peers (the split's ``pretrain_fit`` and ``pretrain_select`` people, whom a
state task never scores; ``models.novelty.peers``) in the person's **cell** -- the levels of the participants
columns the experiment spec names. It has no reference and no update gate, and it learns nothing from the person. It
passes through the same states as every detector (``scorer.window_states``, the one definition): no score on a
burn-in window, although it needs none to learn, so that it is judged on the same days as the per-person detectors.
Beside one, it tells whether a person's own baseline helps.

**The statistic**. For a statistic of value *v* on date D in a cell whose peers hold the median *m* and the
unscaled median absolute deviation MAD on D, the robust *z* is (*v* − *m*) / (1.4826 × MAD) and the score
*q* = Φ(*z*): a growth-chart norm in one line, where an exact mid-rank among the peers would need every peer's value per
date and cell. A feature of ``log_features`` (for example total steps) is taken on log(1 + value), so a person is
compared with their peers' proportions; which features may be, and the refusal of a negative value, are the common-mode term's one
rule (``common_mode.check_log_features``, ``check_log_values``); a circular feature (``day_features.CIRCULAR``) by its circular median
(``forecasters.circular_median``) and its deviations wrapped (``forecasters.wrap``), as the term reads one. A cell whose
MAD is 0 on a date gives that statistic no score there. The chain is the per-person one otherwise:
each feature's unusualness in its direction (``models.schema.unusualness``), each domain's raw score the mean over
its present features, its score *q* against the peers' raw scores of that domain, the daily score the mean of the top
*M* domain scores, and its ``z`` the robust *z* of the daily score among the peers' daily scores -- what the CUSUM and
the EWMA read.

**The cells** (:class:`Cells`; the spec's ``cells``, in **widening order**). Three kinds: ``quantiles`` (a numeric
column cut at the peers' quantiles, ``peers.cut_points``, bands ``0`` .. ``groups − 1``; with ``"cuts": "split"``,
at the cut points the split's freeze record holds for the column instead, ``peers.split_cut_points``, and refused where
it holds none or another number of them, as the common-mode term's strata); ``levels`` (any column, each distinct value
its own level, compared as text, a value listed in ``missing`` or null counting as missing); ``age`` (a
year of birth: the age on a window's date is the date's calendar year less it, banded at ``edges``: ``[40, 60]``
gives ``<40``, ``40-59``, ``60+``). A person is matched on the covariates they have and pooled (``*``) over those they lack; a peer missing a
covariate counts only in the cells that pool over it. **Widening**: where a person's cell holds fewer than
``min_people`` peers with a value of a statistic on that date, the matched covariates are dropped one at a time in
``cells`` order (the first named first) until it holds enough; below ``min_people`` even when pooled,
the statistic has no score that day. Each scored statistic's level is counted and the round records the counts:
:data:`LEVEL_FULL` (the person's own cell, matched on every column), ``missing:<cols>`` (the person's own cell, pooled
over the columns they lack), ``without:<cols>`` for each widening (by the columns it dropped; a person who also lacks a
column is pooled over it too), :data:`LEVEL_POOLED` (every peer), :data:`LEVEL_NONE` and :data:`LEVEL_MAD_ZERO`.

**The table** (:func:`fit_table`, pure). Per date, cell (every combination of matched and pooled covariates) and
statistic: the median, the unscaled MAD and the count over the peers with a value, in **three passes**, all on the
same date: the features; then the peers' own domain raw scores, each peer scored against the first pass exactly as a
scored person is (so in-sample: a peer is in its own cell's median and MAD, recorded); then the peers' daily scores,
from their domain scores against the second pass. Every statistic is read on its own date only, so the passes run
date by date in one sweep, a chunk of whole dates at a time, and nothing larger than a chunk is held beside the
peers' days. A median and a MAD are written only where at least ``min_people`` peers have a value; the count always.

**Online.** A statistic on D reads the peers' windows dated D only: changing any data dated after D moves nothing
dated D or earlier.

**Leakage.** The table reads the peers' days (``peers.read``: the split's ``people`` sets, never
``pretrain_held_out``) and their covariates (``peers.covariates``, which refuses a label column), and no label: the
selection data stay ``task_fit`` ∪ ``task_select`` (``ModelSpec.fits_across_people`` false, as the common-mode term
is).

**On disk**: ``<root>/normalisation/novelty_population_reference/pr-<h16>.parquet`` (:data:`TABLE_COLUMNS`) and
``pr-<h16>.json`` (the settings, the rung's statistics, the cells with their levels, cut points and people per level,
where each column's cut points came from, the people without a value, the participants columns read, the peers' count
and fingerprint, the shards read, the cost), written by this module alone, fitted once and reused
(:func:`fit_or_reuse`), the table first and its record last. The id hashes what decides the table
(:func:`identity`), the split's cut points included where a cell asks for them.

**Scoring** (:func:`score_person`; ``rounds.score_people`` dispatches a round whose configuration is a
:class:`Config`). It writes the per-person scorer's two tables (``scorer._tables``), with the states' flags
(``scorer.window_states``, under the task's burn-in and silence days): ``frozen`` 1 on a dormant window (from a
``known`` to the day before its ``over``), ``burn_in`` 1 on a burn-in window, which has no score, so the alarm
policies' statistics restart there as a per-person detector's do; ``joined`` 1 on every non-dormant window (no gate).
A dormant window outside a burn-in is still scored, for diagnostics only: no alarm policy reads a score marked
``frozen`` (``analysis.novelty.alarms.day_series``). The table travels to a scoring process as its path
(:class:`Reference`), read once per process.

**Many days together** (a rung given ``recent_days`` and ``min_recent``, :class:`Recent`). The recent change
(``models.novelty.recent_change``) asks whether a person's last days, taken together, have been low for them; this form
asks whether the same days have been low for people like them. A rung of one feature with a direction. Each valid day
takes its *q*, its place among the peers of its own date; the score on day D is the average place of the valid days
dated D − ``recent_days`` + 1 to D, at least ``min_recent`` of them, or 1 less that average for a feature read ``low``.
A day of the burn-in is averaged and not scored, and no day before the detector last learned afresh is read
(``change.learned_since``): the recent change's own rules, so that the two differ in whom a person is compared with. For
example, someone whose last 28 days sit at an average place of 0.22 in steps scores 0.78. The score is not standardised
again, so there is no ``z``, no ``daily.m2``, and a domain score is no quantile: only the policies of
``recent_change.POLICIES`` can read it. The table is fitted on that feature alone
(``models.novelty.experiment.rung_features``), and only the feature's own statistic is read.
"""

from __future__ import annotations

import dataclasses
import io
import json
import time
import typing as t

import numpy as np
import pandas as pd
from scipy.special import ndtr
from tqdm.auto import tqdm

from riseup.models import schema as models_schema
from riseup.models.io import runs
from riseup.models.novelty import change
from riseup.models.novelty import common_mode
from riseup.models.novelty import forecasters
from riseup.models.novelty import recent_change
from riseup.models.novelty import scorer as scorer_mod
from riseup.preprocessing import schema
from riseup.preprocessing.io import paths
from riseup.preprocessing.windowing.features import day as day_features

__all__ = [
    "CELL_KINDS",
    "Cells",
    "Config",
    "DIRNAME",
    "FIELDS",
    "LEVEL_FULL",
    "LEVEL_MAD_ZERO",
    "LEVEL_NONE",
    "LEVEL_POOLED",
    "MAD_SCALE",
    "MODEL_KEY",
    "POOLED",
    "RECENT_FIELDS",
    "Recent",
    "Reference",
    "STATEMENT",
    "TABLE_COLUMNS",
    "banded_columns",
    "check_field",
    "fit_or_reuse",
    "fit_table",
    "identity",
    "merge_levels",
    "plan_read",
    "price",
    "read",
    "score_person",
    "statistics",
    "table_paths",
]

#: The registry key of the comparator's stream model (``models.registry``).
MODEL_KEY: str = "population_reference"
#: The recent form's parameters (:class:`Recent`), a rung's own: both or neither.
RECENT_FIELDS: tuple[str, ...] = ("recent_days", "min_recent")
#: How a refusal names the recent form.
RECENT_FORM: str = "a population_reference given recent_days"
#: The ``population_reference`` field's keys, every one required.
FIELDS: tuple[str, ...] = ("people", "cells", "log_features", "min_people")
#: A cell column's kinds (module docstring), and each kind's keys, exactly; ``cuts`` is the one optional key, a
#: ``quantiles`` cell's (``peers.check_cuts``).
CELL_KINDS: tuple[str, ...] = ("quantiles", "levels", "age")
_CELL_KEYS: dict[str, tuple[str, ...]] = {"quantiles": ("column", "kind", "groups"),
                                          "levels": ("column", "kind", "missing"),
                                          "age": ("column", "kind", "edges")}
#: A pooled covariate's level in a cell's name.
POOLED: str = "*"
#: The robust *z*'s scale: a normal variable's MAD is 1/1.4826 of its SD.
MAD_SCALE: float = 1.4826
#: Where the tables live, under the root's ``normalisation/`` (``paths.NORMALISATION_DIRNAME``).
DIRNAME: str = "novelty_population_reference"
#: The table's columns: the window date, the statistic (``models.schema``'s output names), the cell, the median,
#: the unscaled MAD (both null below ``min_people``) and the peers with a value. ``statistic`` and ``cell`` are text,
#: held as categoricals (a few hundred distinct values over millions of rows: the table's memory and its parquet stay
#: small, for example well under a gibibyte at thousands of dates and dozens of cells).
TABLE_COLUMNS: tuple[str, ...] = ("date", "statistic", "cell", "median", "mad", "n_people")
#: The levels a scored statistic is counted by (module docstring); a widening is ``without:<col>[+<col>...]``, the
#: person's own cell pooled over the columns they lack ``missing:<col>[+<col>...]``.
LEVEL_FULL: str = "full"
LEVEL_POOLED: str = "pooled"
LEVEL_NONE: str = "none"
LEVEL_MAD_ZERO: str = "mad_zero"
_WITHOUT: str = "without:"
_MISSING: str = "missing:"
#: What a comparator round records of whom it reads.
STATEMENT: str = ("the population comparator standardises each person's day against the split's peers (the sets "
                  "the population_reference field names, never scored in a state task) on the same date, in the "
                  "person's cell; it has no personal baseline, no burn-in and no update gate, reads no label, and "
                  "fits nothing on a person held out from pre-training, so the selection data stay "
                  "task_fit+task_select")
#: What the table's record says of the peers' own scores in the later passes.
IN_SAMPLE: str = ("the peers' domain and daily scores of the second and third passes are in-sample: each peer is "
                  "scored against medians and MADs of its own cell that hold its own value")

_PID = schema.PARTICIPANT_ID_COLUMN
#: Rows of the peers' days a chunk of the fit holds at most (whole dates, so a date larger than this is one chunk).
_CHUNK_ROWS: int = 250_000


# --- the field, the configuration and the identity ---------------------------------------------------------------


# A whole number that is not a bool: the common-mode term's check, one definition.
_whole = common_mode._whole


def _check_cell(cell: t.Any, at: int) -> dict[str, t.Any]:
    where = f"population_reference.cells[{at}]"
    if not isinstance(cell, dict) or cell.get("kind") not in CELL_KINDS:
        raise ValueError(f"{where} is {{\"column\": <participants column>, \"kind\": one of {list(CELL_KINDS)}, ...}}, "
                         f"got {cell!r}")
    keys = _CELL_KEYS[cell["kind"]]
    optional = ("cuts",) if cell["kind"] == "quantiles" else ()
    if set(cell) - set(optional) != set(keys):
        beside = " (and 'cuts', where the split's record gives the cut points)" if optional else ""
        raise ValueError(f"{where}: a {cell['kind']!r} cell is {{{', '.join(repr(k) for k in keys)}}}, exactly, every "
                         f"key required (each decides the cells){beside}; got {cell!r}")
    column = cell["column"]
    if not isinstance(column, str) or not column or column == _PID:
        raise ValueError(f"{where}.column names a participants column (not {_PID!r}), got {column!r}")
    if cell["kind"] == "quantiles" and (not _whole(cell["groups"]) or cell["groups"] < 2):
        raise ValueError(f"{where}.groups is a whole number of at least 2 bands, got {cell['groups']!r}")
    if "cuts" in cell:
        from riseup.models.novelty import peers

        peers.check_cuts(cell["cuts"], field=f"{where}.cuts")
    if cell["kind"] == "levels":
        missing = cell["missing"]
        if not isinstance(missing, list) or not all(isinstance(v, str) for v in missing) \
                or len(set(missing)) != len(missing):
            raise ValueError(f"{where}.missing lists the distinct answers that count as missing, as text ([] for none), "
                             f"got {missing!r}")
    if cell["kind"] == "age":
        edges = cell["edges"]
        if not isinstance(edges, list) or not edges or not all(_whole(e) and e >= 1 for e in edges) \
                or any(b <= a for a, b in zip(edges, edges[1:])):
            raise ValueError(f"{where}.edges are strictly ascending whole ages of at least 1 (bands <e1, e1-.., ..+), "
                             f"got {edges!r}")
    # ``cuts`` is kept only where given, so a table without it keeps its id.
    return {k: (list(cell[k]) if isinstance(cell[k], list) else cell[k]) for k in (*keys, *optional) if k in cell}


def check_field(value: t.Any) -> dict[str, t.Any]:
    """The experiment's ``population_reference`` field, checked for its form: every key of :data:`FIELDS`.

    ``people`` through ``peers.check_sets``; ``cells`` a list of cell columns in widening order (module docstring),
    each column once; ``log_features`` through ``common_mode.check_log_features`` (the one rule for a log feature:
    names of ``common_mode.LOG_ADMISSIBLE``, returned in ``day_features.ALL_FEATURES`` order); ``min_people`` a
    positive whole number.

    Raises
    ------
    ValueError
        A missing or unknown key, or any part not of its form.
    """
    from riseup.models.novelty import peers

    if not isinstance(value, dict) or set(value) != set(FIELDS):
        raise ValueError(f"population_reference is {{{', '.join(repr(k) + ': ...' for k in FIELDS)}}}, every key "
                         f"required (each decides the comparator's table), got {value!r}")
    try:
        people = peers.check_sets(value["people"])
    except ValueError as error:
        raise ValueError(f"population_reference.people: {error}") from None
    cells = value["cells"]
    if not isinstance(cells, list):
        raise ValueError(f"population_reference.cells is a list of cell columns in widening order, got {cells!r}")
    checked = [_check_cell(c, k) for k, c in enumerate(cells)]
    columns = [c["column"] for c in checked]
    if len(set(columns)) != len(columns):
        raise ValueError(f"population_reference.cells names each column once, got {columns}")
    if not _whole(value["min_people"]) or value["min_people"] < 1:
        raise ValueError(f"population_reference.min_people is a positive whole number, got {value['min_people']!r}")
    return {"people": people, "cells": checked,
            "log_features": common_mode.check_log_features(value["log_features"],
                                                           field="population_reference.log_features"),
            "min_people": int(value["min_people"])}


@dataclasses.dataclass(frozen=True)
class Recent:
    """Which days the recent form averages (module docstring).

    Attributes
    ----------
    recent_days : int
        The recent days are dated D - ``recent_days`` + 1 to D.
    min_recent : int
        The fewest valid days among them for a score, at most ``recent_days``.
    """

    recent_days: int
    min_recent: int

    def __post_init__(self) -> None:
        for name in RECENT_FIELDS:
            value = getattr(self, name)
            if not _whole(value) or value < 1:
                raise ValueError(f"{MODEL_KEY}: {name} is a whole number of days, at least 1, got {value!r}")
        if self.min_recent > self.recent_days:
            raise ValueError(f"{MODEL_KEY}: {self.min_recent} valid days cannot be found among {self.recent_days}")


@dataclasses.dataclass(frozen=True)
class Config:
    """What one comparator round scores (``rounds.score_people`` branches on it): the rung's statistics and the
    field's scale.

    Attributes
    ----------
    reference_id : str
        The table's id (``pr-<h16>``, :func:`identity`): what a scoring process checks its table against.
    features : tuple of str
        The rung's feature list (``models.novelty.experiment.rung_features``).
    domains : tuple of (str, tuple of str)
        Each domain and its features, in order.
    direction : tuple of (str, str)
        ``(feature, "low" | "high")``; a feature absent is two-sided.
    log_features : tuple of str
        The features of ``features`` taken on log(1 + value).
    min_people : int
        The fewest peers with a value a cell must hold on a date to standardise a statistic.
    recent : Recent or None
        The days averaged into one score; ``None`` for one day at a time. It decides no table, so it is in no table's
        identity.
    """

    reference_id: str
    features: tuple[str, ...]
    domains: tuple[tuple[str, tuple[str, ...]], ...]
    direction: tuple[tuple[str, str], ...]
    log_features: tuple[str, ...]
    min_people: int
    recent: Recent | None = None

    def __post_init__(self) -> None:
        if not self.features or len(set(self.features)) != len(self.features) \
                or set(self.features) - set(day_features.ALL_FEATURES):
            raise ValueError(f"features are distinct names of {list(day_features.ALL_FEATURES)}, got "
                             f"{list(self.features)}")
        named = {f for _, fs in self.domains for f in fs} | {f for f, _ in self.direction} | set(self.log_features)
        unknown = sorted(named - set(self.features))
        if unknown:
            raise ValueError(f"feature(s) {unknown} are not in the comparator's feature list {list(self.features)}")
        if not self.domains:
            raise ValueError("the comparator scores at least one domain")
        if any(d not in models_schema.FEATURE_DIRECTIONS for _, d in self.direction):
            raise ValueError(f"a direction is one of {list(models_schema.FEATURE_DIRECTIONS)}, got "
                             f"{dict(self.direction)}")
        refused = sorted(set(self.log_features) - set(common_mode.LOG_ADMISSIBLE))
        if refused:
            raise ValueError(f"{refused} can be negative or is circular, so log(1 + value) does not apply "
                             "(common_mode.LOG_ADMISSIBLE)")
        if not _whole(self.min_people) or self.min_people < 1:
            raise ValueError(f"min_people is a positive whole number, got {self.min_people!r}")
        if self.recent is not None:
            recent_change.check_rung(MODEL_KEY, self.domains, dict(self.direction), model=RECENT_FORM)
            if len(self.features) != 1:
                raise ValueError(f"{RECENT_FORM} scores the one feature it reads, got {list(self.features)}")


def configure(field: t.Mapping[str, t.Any], *, reference_id: str, domains: t.Mapping[str, t.Sequence[str]],
              features: t.Sequence[str], direction: t.Mapping[str, str] | None,
              recent: Recent | None = None) -> Config:
    """The :class:`Config` of a rung (its domains, features and direction, and the days it averages) under the
    experiment's field."""
    features = tuple(features)
    return Config(reference_id=str(reference_id), features=features,
                  domains=tuple((name, tuple(fs)) for name, fs in domains.items()),
                  direction=tuple(sorted((direction or {}).items())),
                  log_features=tuple(f for f in field["log_features"] if f in features),
                  min_people=int(field["min_people"]), recent=recent)


def statistics(config: Config) -> tuple[str, ...]:
    """The statistics the table holds and a round scores, in the passes' order: each feature's
    (``models.schema.feature_output``), each domain's (``domain_output``), the daily score's (``daily_output``)."""
    return (*(models_schema.feature_output(f) for f in config.features),
            *(models_schema.domain_output(d) for d, _ in config.domains),
            *(models_schema.daily_output(m) for m in scorer_mod.TOP_M))


def identity(settings: t.Mapping[str, t.Any], *, domains: t.Mapping[str, t.Sequence[str]], features: t.Sequence[str],
             direction: t.Mapping[str, str], split_id: str, canonical_build_id: str | None,
             unit: t.Mapping[str, int], day: t.Mapping[str, t.Any], participants_fingerprint: str,
             people_fingerprint: str,
             split_cut_points: t.Mapping[str, t.Sequence[float]] | None = None) -> dict[str, t.Any]:
    """``{"id": "pr-<h16>", <the settings>, "people_fingerprint": ...}``: what the comparator rung's learner inputs carry.
    A table with cells banded at the split's cut points also carries them, ``"split_cut_points": {<column>: [...]}``
    (``peers.hashed_cut_points``), and :func:`fit_or_reuse` bands the peers at those very values.

    The hash (``runs.h16``) is over what decides the table: the settings, the rung's domains, features and direction
    (the second and third passes read them), the split, the canonical build, the streamed day's unit, the
    experiment's ``day`` block, the participants file over the cell columns (``peers.covariates_fingerprint``), the
    peers' fingerprint (``runs.people_fingerprint``) and, where a cell asks for them, the split's cut points
    (``peers.split_cut_points``).

    Raises
    ------
    ValueError
        The split's cut points missing for a column that asks for them, or given for one that does not.
    """
    from riseup.models.novelty import peers

    recorded = peers.hashed_cut_points(banded_columns(settings), split_cut_points)
    content = {"settings": dict(settings), "domains": [[d, list(fs)] for d, fs in domains.items()],
               "features": list(features), "direction": dict(sorted(dict(direction).items())), "split_id": split_id,
               "canonical_build_id": canonical_build_id,
               "unit": {k: int(unit[k]) for k in ("epoch_length_s", "day_start_hour", "min_worn_hours")},
               "day": dict(day), "participants_fingerprint": participants_fingerprint,
               "people_fingerprint": people_fingerprint, **recorded}
    return {"id": f"pr-{runs.h16(content)}", **dict(settings), "people_fingerprint": people_fingerprint, **recorded}


def settings_of(reference_identity: t.Mapping[str, t.Any]) -> dict[str, t.Any]:
    """The field's settings out of an identity (:func:`identity`)."""
    return {k: reference_identity[k] for k in FIELDS}


def banded_columns(settings: t.Mapping[str, t.Any]) -> list[dict[str, t.Any]]:
    """The ``quantiles`` cells, the columns the comparator bands people by, as ``peers.split_cut_points`` reads them."""
    return [dict(c) for c in settings["cells"] if c["kind"] == "quantiles"]


# --- the cells ---------------------------------------------------------------------------------------------------


def _age_labels(edges: t.Sequence[int]) -> tuple[str, ...]:
    edges = [int(e) for e in edges]
    middle = [f"{a}-{b - 1}" for a, b in zip(edges, edges[1:])]
    return (f"<{edges[0]}", *middle, f"{edges[-1]}+")


@dataclasses.dataclass(frozen=True)
class Cells:
    """The cell columns as fitted (module docstring): each column's kind and level labels, with its cut points
    (``quantiles``), its edges (``age``) or its missing answers (``levels``).

    A cell is one level or :data:`POOLED` per column; cell indices are mixed-radix, the first column most
    significant, ``n_cells`` of them, and :attr:`empty` (``n_cells``) is a cell no peer is in (a scored person's level
    no peer holds). A person's codes per column: a level's index, ``-1`` missing, ``-2`` a level no peer holds.
    """

    columns: tuple[str, ...]
    kinds: tuple[str, ...]
    labels: tuple[tuple[str, ...], ...]
    cut_points: tuple[tuple[float, ...], ...]
    edges: tuple[tuple[int, ...], ...]
    missing: tuple[tuple[str, ...], ...]

    @property
    def sizes(self) -> np.ndarray:
        return np.array([len(levels) for levels in self.labels], dtype="int64")

    @property
    def strides(self) -> np.ndarray:
        sizes = self.sizes + 1
        return np.array([int(np.prod(sizes[k + 1:])) for k in range(len(sizes))], dtype="int64")

    @property
    def n_cells(self) -> int:
        return int(np.prod(self.sizes + 1)) if len(self.columns) else 1

    @property
    def empty(self) -> int:
        return self.n_cells

    @property
    def pooled_cell(self) -> int:
        return int((self.sizes * self.strides).sum()) if len(self.columns) else 0

    @classmethod
    def fit(cls, cells: t.Sequence[t.Mapping[str, t.Any]], covariates: pd.DataFrame,
            split_cut_points: t.Mapping[str, t.Sequence[float]] | None = None) -> "Cells":
        """The cells over the peers' covariates (``peers.covariates``): the quantiles' cut points
        (``peers.cuts_in_force``: the peers' own, or ``split_cut_points`` where the cell asks for the split's) and the
        levels the peers hold (sorted as text). Pure.

        Raises
        ------
        ValueError
            A ``quantiles`` column no peer has a value of, or one asking for the split's cut points, not given; an
            ``age`` column holding a value that is not a whole year.
        """
        from riseup.models.novelty import peers

        labels, cuts, edges, missing = [], [], [], []
        for cell in cells:
            column, kind = cell["column"], cell["kind"]
            values = covariates[column]
            if kind == "quantiles":
                points = peers.cuts_in_force(cell, _numbers(values, column), split_cut_points)
                labels.append(tuple(str(k) for k in range(int(cell["groups"]))))
                cuts.append(tuple(float(c) for c in points))
                edges.append(())
                missing.append(())
            elif kind == "levels":
                text, absent = _texts(values, cell["missing"])
                labels.append(tuple(sorted(set(text[~absent]))))
                cuts.append(())
                edges.append(())
                missing.append(tuple(cell["missing"]))
            else:
                _years(values, column)
                labels.append(_age_labels(cell["edges"]))
                cuts.append(())
                edges.append(tuple(int(e) for e in cell["edges"]))
                missing.append(())
        return cls(columns=tuple(c["column"] for c in cells), kinds=tuple(c["kind"] for c in cells),
                   labels=tuple(labels), cut_points=tuple(cuts), edges=tuple(edges), missing=tuple(missing))

    def record(self) -> list[dict[str, t.Any]]:
        """What the table's JSON holds of the cells (:meth:`from_record` reads it back)."""
        out = []
        for k, column in enumerate(self.columns):
            entry = {"column": column, "kind": self.kinds[k], "levels": list(self.labels[k])}
            if self.kinds[k] == "quantiles":
                entry["cut_points"] = list(self.cut_points[k])
            elif self.kinds[k] == "age":
                entry["edges"] = list(self.edges[k])
            else:
                entry["missing"] = list(self.missing[k])
            out.append(entry)
        return out

    @classmethod
    def from_record(cls, entries: t.Sequence[t.Mapping[str, t.Any]]) -> "Cells":
        return cls(columns=tuple(e["column"] for e in entries), kinds=tuple(e["kind"] for e in entries),
                   labels=tuple(tuple(e["levels"]) for e in entries),
                   cut_points=tuple(tuple(float(c) for c in e.get("cut_points", ())) for e in entries),
                   edges=tuple(tuple(int(c) for c in e.get("edges", ())) for e in entries),
                   missing=tuple(tuple(e.get("missing", ())) for e in entries))

    def person_codes(self, covariates: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Each person's fixed codes ``(n, K)`` (an ``age`` column's code is ``0`` where a year is held, its band
        depending on the date) and the years of birth ``(n, K)`` (NaN but in an ``age`` column)."""
        n, k_cols = len(covariates), len(self.columns)
        codes = np.zeros((n, k_cols), dtype="int64")
        years = np.full((n, k_cols), np.nan)
        for k, column in enumerate(self.columns):
            values = covariates[column]
            if self.kinds[k] == "quantiles":
                from riseup.models.novelty import peers

                codes[:, k] = peers.band_of(_numbers(values, column), np.array(self.cut_points[k], dtype="float64"))
            elif self.kinds[k] == "levels":
                text, absent = _texts(values, self.missing[k])
                index = {level: i for i, level in enumerate(self.labels[k])}
                codes[:, k] = [-1 if a else index.get(v, -2) for v, a in zip(text, absent)]
            else:
                year = _years(values, column)
                years[:, k] = year
                codes[:, k] = np.where(np.isnan(year), -1, 0)
        return codes, years

    def row_codes(self, codes: np.ndarray, years: np.ndarray, day_numbers: np.ndarray) -> np.ndarray:
        """The codes per row (``codes`` and ``years`` row-aligned with ``day_numbers``): an ``age`` column's band on the
        row's date, ``searchsorted(edges, year(D) − year of birth, "right")``."""
        out = np.array(codes, dtype="int64", copy=True)
        ages = [k for k, kind in enumerate(self.kinds) if kind == "age"]
        if ages:
            calendar = np.asarray(day_numbers, dtype="int64").astype("datetime64[D]").astype("datetime64[Y]")
            year = calendar.astype("int64") + 1970
            for k in ages:
                age = year - years[:, k]
                band = np.searchsorted(np.array(self.edges[k], dtype="float64"), age, side="right")
                out[:, k] = np.where(np.isnan(years[:, k]), -1, band)
        return out

    def cell_of(self, codes: np.ndarray, matched: np.ndarray) -> np.ndarray:
        """Each row's cell matching the columns ``matched`` (``(n, K)`` or ``(K,)`` bool) and pooling the rest;
        :attr:`empty` where a matched column holds ``-2``. A matched ``-1`` is the caller's to exclude."""
        if not len(self.columns):
            return np.zeros(len(codes), dtype="int64")
        matched = np.broadcast_to(np.asarray(matched, dtype=bool), codes.shape)
        level = np.where(matched, codes, self.sizes[None, :])
        cell = (np.clip(level, 0, None) * self.strides[None, :]).sum(axis=1)
        return np.where((matched & (codes == -2)).any(axis=1), self.empty, cell)

    def steps(self, codes: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The widening sequence of each row (module docstring): ``(cells, levels)``, both ``(n, K + 1)``. Step *w*
        drops the first *w* of the row's matched columns in ``cells`` order (a missing column is never matched); a row
        with fewer matched columns repeats its last, pooled, step. ``levels`` is each step's level code
        (:meth:`level_label`): at a widening step the bitmask (bit *k*: column *k*) of the columns widening dropped; at
        step 0, which drops none, the bitmask of the columns the row lacks shifted left by *K* (bit *K* + *k*: column
        *k* missing), so the person's own cell is told apart from one pooled because a value is missing."""
        n, k_cols = codes.shape
        matched0 = codes != -1
        rank = np.cumsum(matched0, axis=1)
        cells = np.empty((n, k_cols + 1), dtype="int64")
        levels = np.empty((n, k_cols + 1), dtype="int64")
        bits = (1 << np.arange(k_cols, dtype="int64"))[None, :]
        for w in range(k_cols + 1):
            keep = matched0 & (rank > w)
            cells[:, w] = self.cell_of(codes, keep)
            levels[:, w] = ((matched0 & ~keep) * bits).sum(axis=1)
        levels[:, 0] = ((~matched0) * bits).sum(axis=1) << k_cols
        return cells, levels

    def names(self) -> list[str]:
        """Every cell's name in index order: ``<column>=<level>`` per column joined by ``|``, :data:`POOLED` for pooled
        (``""`` with no cell column)."""
        if not len(self.columns):
            return [""]
        names = [""]
        for k, column in enumerate(self.columns):
            levels = [*self.labels[k], POOLED]
            names = [f"{prefix}{'|' if prefix else ''}{column}={level}" for prefix in names for level in levels]
        if len(set(names)) != len(names):
            raise ValueError("the cells' names are ambiguous (a level holds '|' or '='); rename the level in the "
                             "participants file or list it as missing")
        return names

    def level_label(self, code: int) -> str:
        """A step's label (:meth:`steps`' level code): ``without:<column>[+<column>...]`` for a widening, by the columns
        it dropped; ``missing:<column>[+<column>...]`` for the person's own cell pooled over the columns they lack;
        :data:`LEVEL_FULL` for their own cell matched on every column."""
        k_cols = len(self.columns)
        dropped, missing = code & ((1 << k_cols) - 1), code >> k_cols
        if dropped:
            return _WITHOUT + "+".join(c for k, c in enumerate(self.columns) if dropped >> k & 1)
        if missing:
            return _MISSING + "+".join(c for k, c in enumerate(self.columns) if missing >> k & 1)
        return LEVEL_FULL


def _numbers(values: pd.Series, column: str) -> np.ndarray:
    try:
        return pd.to_numeric(values, errors="raise").astype("float64").to_numpy()
    except (TypeError, ValueError):
        raise ValueError(f"participants column {column!r} is read as a number and holds {values.dtype}") from None


def _texts(values: pd.Series, missing: t.Collection[str]) -> tuple[np.ndarray, np.ndarray]:
    text = values.astype("string")
    absent = text.isna().to_numpy() | text.isin(list(missing)).fillna(False).to_numpy()
    return text.fillna("").to_numpy(dtype=object), absent


def _years(values: pd.Series, column: str) -> np.ndarray:
    year = _numbers(values, column)
    held = ~np.isnan(year)
    if (np.mod(year[held], 1) != 0).any():
        raise ValueError(f"participants column {column!r} is read as a year of birth and holds a value that is not a "
                         "whole year")
    return year


# --- the table: group statistics and standardising -----------------------------------------------------------------


def _periods(names: t.Sequence[str]) -> np.ndarray:
    return np.array([day_features.CIRCULAR.get(n, np.nan) for n in names], dtype="float64")


def _block_stats(block: np.ndarray, periods: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """``(median, mad, count)`` of each column of ``block`` (NaN ignored): the median (``forecasters``' rule; the
    circular median for a circular column) and the unscaled MAD of the (wrapped) deviations from it."""
    count = (~np.isnan(block)).sum(axis=0)
    linear = np.isnan(periods)
    centre = np.full(block.shape[1], np.nan)
    if linear.any():
        centre[linear] = forecasters._medians(block[:, linear], None)
    deviation = block - centre[None, :]
    for j in np.flatnonzero(~linear):
        centre[j] = forecasters.circular_median(block[:, j], float(periods[j]))
        deviation[:, j] = forecasters.wrap(block[:, j] - centre[j], float(periods[j]))
    mad = forecasters._medians(np.abs(deviation), None)
    return centre, mad, count


def _group_stats(values: np.ndarray, local_day: np.ndarray, codes: np.ndarray, cells: Cells, n_days: int,
                 periods: np.ndarray, min_people: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per (local date, cell, column): the median, MAD and count over the rows (``values`` ``(n, S)``) in each of every
    combination of matched and pooled columns; a row missing a matched column is in none of that combination's cells.
    Returns ``(T, n_cells + 1, S)`` arrays (the last cell :attr:`Cells.empty`, empty); the median and MAD NaN below
    ``min_people``."""
    n_cells, k_cols, width = cells.n_cells, len(cells.columns), values.shape[1]
    median = np.full((n_days, n_cells + 1, width), np.nan)
    mad = np.full((n_days, n_cells + 1, width), np.nan)
    count = np.zeros((n_days, n_cells + 1, width), dtype="int32")
    for combination in range(1 << k_cols):
        matched = np.array([combination >> k & 1 for k in range(k_cols)], dtype=bool)
        valid = (codes[:, matched] >= 0).all(axis=1) if matched.any() else np.ones(len(codes), dtype=bool)
        rows = np.flatnonzero(valid)
        if not rows.size:
            continue
        key = local_day[rows].astype("int64") * (n_cells + 1) + cells.cell_of(codes[rows], matched)
        order = np.argsort(key, kind="stable")
        rows, key = rows[order], key[order]
        starts = np.flatnonzero(np.concatenate([[True], key[1:] != key[:-1]]))
        ends = np.concatenate([starts[1:], [len(key)]])
        for a, b in zip(starts, ends):
            d, c = divmod(int(key[a]), n_cells + 1)
            m, s, n = _block_stats(values[rows[a:b]], periods)
            count[d, c] = n
            enough = n >= int(min_people)
            median[d, c] = np.where(enough, m, np.nan)
            mad[d, c] = np.where(enough, s, np.nan)
    return median, mad, count


def _special_codes(k_cols: int) -> tuple[int, int, int]:
    """A scored statistic's level codes beyond the steps' (``Cells.steps``, ``< 4 ** K``): pooled, none, MAD 0."""
    base = 1 << (2 * k_cols)
    return base, base + 1, base + 2          # pooled, none, MAD 0


def _standardise(values: np.ndarray, day_index: np.ndarray, steps: np.ndarray, step_levels: np.ndarray,
                 median: np.ndarray, mad: np.ndarray, count: np.ndarray, *, min_people: int, periods: np.ndarray,
                 pooled_cell: int, k_cols: int) -> tuple[np.ndarray, np.ndarray]:
    """Each row's robust *z* per column against its cell on its date (module docstring): the first widening step whose
    cell holds at least ``min_people`` values; ``(z, level)``, ``level`` that step's level code (``Cells.steps``), or
    the pooled, none and MAD-0 codes (:func:`_special_codes`); ``-1`` where the row has no value. ``day_index``
    ``-1``: a date the table does not hold (no score)."""
    n, width = values.shape
    z = np.full((n, width), np.nan)
    level = np.full((n, width), -1, dtype="int64")
    if not n or not width:
        return z, level
    pooled_code, none_code, mad_zero_code = _special_codes(k_cols)
    present = ~np.isnan(values)
    if not count.shape[0]:                     # a table with no date: nothing to stand against
        return z, np.where(present, none_code, -1)
    held = day_index >= 0
    d = np.where(held, day_index, 0)
    columns = np.arange(width)
    gathered = count[d[:, None, None], steps[:, :, None], columns[None, None, :]]      # (n, W, S)
    enough = (gathered >= int(min_people)) & held[:, None, None]
    reached = enough.any(axis=1)
    first = enough.argmax(axis=1)                                                      # (n, S)
    rows = np.arange(n)[:, None]
    cell = steps[rows, first]
    centre = median[d[:, None], cell, columns[None, :]]
    spread = mad[d[:, None], cell, columns[None, :]]
    deviation = values - centre
    for j in np.flatnonzero(~np.isnan(periods)):
        deviation[:, j] = forecasters.wrap(deviation[:, j], float(periods[j]))
    scored = present & reached & (spread > 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        z = np.where(scored, deviation / (MAD_SCALE * spread), np.nan)
    level = np.where(cell == pooled_cell, pooled_code, step_levels[rows, first])
    level = np.where(reached & ~(spread > 0), mad_zero_code, level)
    level = np.where(reached, level, none_code)
    level = np.where(present, level, -1)
    return z, level


def _top_m_rows(scores: np.ndarray, m: int) -> np.ndarray:
    """Each row's mean of its top ``m`` present scores, NaN with fewer than ``m`` (``scorer._top_m``, row by row)."""
    present = (~np.isnan(scores)).sum(axis=1)
    out = np.full(len(scores), np.nan)
    ready = present >= m
    if ready.any():
        ordered = np.sort(np.where(np.isnan(scores[ready]), -np.inf, scores[ready]), axis=1)
        out[ready] = ordered[:, -m:].mean(axis=1)
    return out


def _chain(z_features: np.ndarray, kinds: np.ndarray, membership: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``(q, raw)``: each feature's *q* = Φ(*z*) and each domain's raw score, the mean directional unusualness of its
    present features (``models.schema.unusualness``, ``scorer._domain_means``)."""
    q = ndtr(z_features)
    _, directional = models_schema.unusualness(q, kinds)
    return q, scorer_mod._domain_means(directional, membership)


def _daily(domain_q: np.ndarray) -> np.ndarray:
    """``(n, len(TOP_M))``: the mean of each row's top *M* domain scores, per *M* of ``scorer.TOP_M``."""
    return np.stack([_top_m_rows(domain_q, m) for m in scorer_mod.TOP_M], axis=1) if len(domain_q) else \
        np.zeros((0, len(scorer_mod.TOP_M)))


def _transform(values: np.ndarray, features: t.Sequence[str], log_features: t.Collection[str]) -> np.ndarray:
    """``values`` (float64, a copy) with each log feature on log(1 + value).

    Raises
    ------
    ValueError
        A log feature holding a negative value (``common_mode.check_log_values``, the term's rule).
    """
    out = np.array(values, dtype="float64", copy=True)
    for j, name in enumerate(features):
        if name in log_features:
            common_mode.check_log_values(out[:, j], str(name))
            out[:, j] = np.log1p(out[:, j])
    return out


def _domain_layout(config: Config) -> tuple[np.ndarray, np.ndarray]:
    names = list(config.features)
    position = {f: j for j, f in enumerate(names)}
    columns = [np.array([position[f] for f in fs], dtype="int64") for _, fs in config.domains]
    return models_schema.direction_kinds(names, dict(config.direction)), scorer_mod._membership(columns, len(names))


def _chunks(day_numbers: np.ndarray, rows: int) -> list[tuple[int, int]]:
    """Row ranges of whole dates, each about ``rows`` long (a date longer is one range); ``day_numbers`` sorted."""
    if not len(day_numbers):
        return []
    starts = np.flatnonzero(np.concatenate([[True], day_numbers[1:] != day_numbers[:-1]]))
    out, a = [], 0
    for s in starts[1:]:
        if s - a >= rows:
            out.append((a, int(s)))
            a = int(s)
    out.append((a, len(day_numbers)))
    return out


def fit_table(days, covariates: pd.DataFrame, *, settings: t.Mapping[str, t.Any], config: Config,
              progress: bool = True, split_cut_points: t.Mapping[str, t.Sequence[float]] | None = None
              ) -> tuple[pd.DataFrame, dict[str, t.Any]]:
    """The table from the peers' days (module docstring): ``(table, record part)``. Pure.

    Parameters
    ----------
    days : peers.PeerDays
        The peers' eligible windows, sorted by ``(day, person)``, holding every feature of ``config.features``.
    covariates : pandas.DataFrame
        ``peers.covariates`` of ``days.people`` over the cell columns, in ``days.people``' order.
    settings : mapping
        The field (:func:`check_field`).
    config : Config
        The rung's statistics.
    split_cut_points : mapping, optional
        The split's cut points by column (``peers.split_cut_points``), for the cells that ask for them.

    Returns
    -------
    (pandas.DataFrame, dict)
        The table (:data:`TABLE_COLUMNS`), and what the record holds of it: the cells (levels, cut points), where each
        ``quantiles`` column's cut points came from, the people per level and without a value, the rows and the seconds.
    """
    from riseup.models.novelty import peers

    started = time.perf_counter()
    if list(covariates[_PID].astype(str)) != list(days.people):
        raise ValueError("the peers' covariates are one row per person of the peers' days, in their order")
    cells = Cells.fit(settings["cells"], covariates, split_cut_points)
    person_codes, person_years = cells.person_codes(covariates)
    names = list(config.features)
    missing = sorted(set(names) - set(days.features))
    if missing:
        raise ValueError(f"the peers' days hold no {missing}")
    take = [list(days.features).index(f) for f in names]
    kinds, membership = _domain_layout(config)
    feature_periods = _periods(names)
    stats = statistics(config)
    linear = np.full(len(config.domains), np.nan)        # domain raw scores: linear
    daily_periods = np.full(len(scorer_mod.TOP_M), np.nan)
    k_cols = len(cells.columns)
    parts = []
    ranges = _chunks(np.asarray(days.day), _CHUNK_ROWS)
    for a, b in tqdm(ranges, desc="population reference", unit="chunk", disable=not progress):
        numbers = np.asarray(days.day[a:b], dtype="int64")
        dates, local = np.unique(numbers, return_inverse=True)
        who = np.asarray(days.person[a:b], dtype="int64")
        codes = cells.row_codes(person_codes[who], person_years[who], numbers)
        steps, step_levels = cells.steps(codes)
        x = _transform(days.values[a:b][:, take], names, config.log_features)
        common = {"min_people": int(config.min_people), "pooled_cell": cells.pooled_cell, "k_cols": k_cols}
        f_stats = _group_stats(x, local, codes, cells, len(dates), feature_periods, config.min_people)
        z_f, _ = _standardise(x, local, steps, step_levels, *f_stats, periods=feature_periods, **common)
        _, raw = _chain(z_f, kinds, membership)
        d_stats = _group_stats(raw, local, codes, cells, len(dates), linear, config.min_people)
        z_d, _ = _standardise(raw, local, steps, step_levels, *d_stats, periods=linear, **common)
        daily = _daily(ndtr(z_d))
        y_stats = _group_stats(daily, local, codes, cells, len(dates), daily_periods, config.min_people)
        median = np.concatenate([f_stats[0], d_stats[0], y_stats[0]], axis=2)[:, :-1]
        mad = np.concatenate([f_stats[1], d_stats[1], y_stats[1]], axis=2)[:, :-1]
        count = np.concatenate([f_stats[2], d_stats[2], y_stats[2]], axis=2)[:, :-1]
        t_at, c_at, s_at = np.nonzero(count)
        parts.append(pd.DataFrame({"day": dates[t_at], "statistic": s_at, "cell": c_at,
                                   "median": median[t_at, c_at, s_at], "mad": mad[t_at, c_at, s_at],
                                   "n_people": count[t_at, c_at, s_at].astype("int64")}))
    table = _long(parts, stats, cells)
    record = {"cells": cells.record(),
              "cut_points_from": {c["column"]: peers.cuts_from(c) for c in banded_columns(settings)},
              **_people_per_level(cells, covariates, person_codes),
              "statistics": list(stats), "n_rows": int(len(table)),
              "n_rows_with_value": int(table["median"].notna().sum()),
              "n_rows_below_min_people": int(table["median"].isna().sum()),
              "dates": None if table.empty else [str(table["date"].min().date()), str(table["date"].max().date())],
              "n_peer_windows": int(len(days.day)), "fit_seconds": round(time.perf_counter() - started, 3)}
    return table, record


def _long(parts: list[pd.DataFrame], stats: t.Sequence[str], cells: Cells) -> pd.DataFrame:
    if not parts or not sum(len(p) for p in parts):
        return _typed(pd.DataFrame({c: [] for c in TABLE_COLUMNS}))
    frame = pd.concat(parts, ignore_index=True)
    names = cells.names()
    out = pd.DataFrame({
        "date": frame["day"].to_numpy().astype("int64").astype("datetime64[D]").astype("datetime64[ns]"),
        "statistic": pd.Categorical.from_codes(frame["statistic"].to_numpy(), categories=list(stats)),
        "cell": pd.Categorical.from_codes(frame["cell"].to_numpy(), categories=names),
        "median": frame["median"].to_numpy(), "mad": frame["mad"].to_numpy(),
        "n_people": frame["n_people"].to_numpy()})
    return _typed(out)


def _typed(frame: pd.DataFrame) -> pd.DataFrame:
    out = frame.astype({"date": "datetime64[ns]", "median": "float64", "mad": "float64", "n_people": "int64"})
    for column in ("statistic", "cell"):
        values = out[column]
        if not isinstance(values.dtype, pd.CategoricalDtype):
            values = values.astype("string").astype("category")
        out[column] = values.cat.rename_categories(lambda c: str(c))
    return out[list(TABLE_COLUMNS)].reset_index(drop=True)


def _codes(values: pd.Series, index: t.Mapping[str, int]) -> np.ndarray:
    """A categorical column's values as positions in ``index`` (``-1`` for one it does not hold), mapped once per
    category."""
    categories = np.array([index.get(str(c), -1) for c in values.cat.categories], dtype="int64")
    codes = values.cat.codes.to_numpy()
    return np.where(codes >= 0, categories[np.clip(codes, 0, None)] if len(categories) else -1, -1)


def _people_per_level(cells: Cells, covariates: pd.DataFrame, codes: np.ndarray) -> dict[str, t.Any]:
    """The peers per level of each fixed column and without a value of each column (exact counts, inside the root)."""
    per_level, without = {}, {}
    for k, column in enumerate(cells.columns):
        without[column] = int((codes[:, k] == -1).sum())
        if cells.kinds[k] != "age":
            per_level[column] = {label: int((codes[:, k] == i).sum()) for i, label in enumerate(cells.labels[k])}
    return {"people_per_level": per_level, "people_without_value": without, "n_people": int(len(covariates))}


# --- scoring ---------------------------------------------------------------------------------------------------------


@dataclasses.dataclass
class _Dense:
    """The table as the scorer reads it: ``(T, n_cells + 1, S)`` medians, MADs and counts over its sorted dates."""

    dates: np.ndarray
    median: np.ndarray
    mad: np.ndarray
    count: np.ndarray


def _dense(table: pd.DataFrame, cells: Cells, stats: t.Sequence[str]) -> _Dense:
    """The long table (:data:`TABLE_COLUMNS`) as :class:`_Dense`.

    Raises
    ------
    ValueError
        A statistic or a cell the configuration and the cells do not name: a table fitted for something else.
    """
    table = _typed(table)
    stat_index = {s: i for i, s in enumerate(stats)}
    cell_index = {c: i for i, c in enumerate(cells.names())}
    day_numbers = table["date"].to_numpy().astype("datetime64[D]").astype("int64")
    dates = np.unique(day_numbers)
    s_at, c_at = _codes(table["statistic"], stat_index), _codes(table["cell"], cell_index)
    if (s_at < 0).any() or (c_at < 0).any():
        unknown = sorted({*table["statistic"][s_at < 0].astype(str), *table["cell"][c_at < 0].astype(str)})
        raise ValueError(f"the population reference holds statistics or cells {unknown[:5]} its configuration does "
                         "not name: it was fitted for another rung or other cells")
    t_at = np.searchsorted(dates, day_numbers)
    shape = (len(dates), cells.n_cells + 1, len(stats))
    median, mad = np.full(shape, np.nan), np.full(shape, np.nan)
    count = np.zeros(shape, dtype="int32")
    median[t_at, c_at, s_at] = table["median"].to_numpy(dtype="float64")
    mad[t_at, c_at, s_at] = table["mad"].to_numpy(dtype="float64")
    count[t_at, c_at, s_at] = table["n_people"].to_numpy(dtype="int64")
    return _Dense(dates=dates, median=median, mad=mad, count=count)


#: Tables read in this process, by (root, id): a scoring process reads its table once (:meth:`Reference.dense`).
_LOADED: dict[tuple[str, str], _Dense] = {}


class Reference:
    """What a comparator round scores against (``rounds.StreamTask.population_reference``): the table, its cells and
    the scored people's codes.

    Pickled into each scoring process without the table when it was read from a root (``source``): each process reads
    the table once, from the root, and keeps it (:data:`_LOADED`), so a part carries the scored people's codes only.
    """

    def __init__(self, *, reference_id: str, cells: Cells, statistics: t.Sequence[str], people: t.Sequence[str],
                 codes: np.ndarray, years: np.ndarray, dense: _Dense | None = None,
                 source: tuple[paths.StorePath, t.Any] | None = None) -> None:
        if dense is None and source is None:
            raise ValueError("a population reference holds its table or the root it is read from")
        self.reference_id = str(reference_id)
        self.cells = cells
        self.statistics = tuple(statistics)
        self.people = {str(p): i for i, p in enumerate(people)}
        self.codes = np.asarray(codes, dtype="int64")
        self.years = np.asarray(years, dtype="float64")
        self._dense = dense
        self.source = source

    @classmethod
    def build(cls, table: pd.DataFrame, record: t.Mapping[str, t.Any], covariates: pd.DataFrame, *,
              source: tuple[paths.StorePath, t.Any] | None = None, keep_table: bool = True) -> "Reference":
        """The reference of a fitted table and its record, for the people of ``covariates`` (``peers.covariates`` of
        the scored people over the cell columns)."""
        cells = Cells.from_record(record["cells"])
        codes, years = cells.person_codes(covariates)
        dense = _dense(table, cells, record["statistics"]) if keep_table or source is None else None
        if source is not None and dense is not None:
            _LOADED[(str(source[0]), str(record["id"]))] = dense
        return cls(reference_id=record["id"], cells=cells, statistics=record["statistics"],
                   people=list(covariates[_PID].astype(str)), codes=codes, years=years, dense=dense, source=source)

    def __getstate__(self) -> dict[str, t.Any]:
        state = dict(self.__dict__)
        if self.source is not None:
            state["_dense"] = None
        return state

    def dense(self) -> _Dense:
        """The table, read from ``source`` once per process when it was not carried."""
        if self._dense is None:
            key = (str(self.source[0]), self.reference_id)
            if key not in _LOADED:
                held = read(self.source[0], self.reference_id, filesystem=self.source[1])
                if held is None:
                    raise FileNotFoundError(f"the population reference {self.reference_id} is not on {self.source[0]}")
                _LOADED[key] = _dense(held[0], self.cells, self.statistics)
            self._dense = _LOADED[key]
        return self._dense

    def codes_of(self, person: str) -> tuple[np.ndarray, np.ndarray]:
        """A scored person's codes and years (all missing for a person the reference was not built for)."""
        k_cols = len(self.cells.columns)
        at = self.people.get(str(person))
        if at is None:
            return np.full(k_cols, -1, dtype="int64"), np.full(k_cols, np.nan)
        return self.codes[at], self.years[at]


def _add_levels(levels: dict, stats: t.Sequence[str], codes: np.ndarray, cells: Cells) -> None:
    """Counts of ``codes`` (``(n, S)``, :func:`_standardise`'s levels) per statistic and label, added into ``levels``."""
    pooled_code, none_code, mad_zero_code = _special_codes(len(cells.columns))
    for j, statistic in enumerate(stats):
        column = codes[:, j]
        held = levels.setdefault(statistic, {})
        for code, n in zip(*np.unique(column[column >= 0], return_counts=True)):
            label = (LEVEL_POOLED if code == pooled_code else LEVEL_NONE if code == none_code
                     else LEVEL_MAD_ZERO if code == mad_zero_code else cells.level_label(int(code)))
            held[label] = held.get(label, 0) + int(n)


def merge_levels(into: dict, part: t.Mapping[str, t.Mapping[str, int]] | None) -> dict:
    """``part``'s counts (``{statistic: {level: n}}``) added into ``into``; returns ``into``."""
    for statistic, by_level in (part or {}).items():
        held = into.setdefault(statistic, {})
        for label, n in by_level.items():
            held[label] = held.get(label, 0) + int(n)
    return into


def score_person(days, features: pd.DataFrame, events: scorer_mod.PersonEvents, config: Config,
                 reference: Reference, *, min_history_days: int, reset_after_days: int,
                 levels: dict | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """One person's comparator scores (module docstring): the ``scores`` and ``feature_scores`` rows, as
    ``scorer.score_person`` writes them.

    Parameters
    ----------
    days : windowing.stream.StreamDays
    features : pandas.DataFrame
        Their day features, one row per window, holding ``config.features``.
    events : scorer.PersonEvents
        Their knowledge dates: a window in a dormant stretch is marked ``frozen``, and ``joined`` 0.
    config : Config
    reference : Reference
    min_history_days, reset_after_days : int
        The task's burn-in and silence days, which set the states (``scorer.window_states``): a burn-in window has
        no score.
    levels : dict, optional
        When given, each scored statistic's level is counted into it (``{statistic: {level: n}}``); of the recent form,
        its feature's on every day placed, the burn-in's included.

    Raises
    ------
    ValueError
        A reference fitted for another configuration.
    """
    if reference.reference_id != config.reference_id or reference.statistics != statistics(config):
        raise ValueError(f"the population reference {reference.reference_id} was fitted for other statistics than "
                         f"the round's ({config.reference_id})")
    n = len(days)
    names = list(config.features)
    x = _transform(features[names].to_numpy(dtype="float64") if n else np.zeros((0, len(names))), names,
                   config.log_features)
    numbers = days.dates.values.astype("datetime64[D]").astype("int64") if n else np.zeros(0, dtype="int64")
    processed = np.asarray(days.scored, dtype=bool) if n else np.zeros(0, dtype=bool)
    states = scorer_mod.window_states(numbers, processed, events, min_history_days=int(min_history_days),
                                      silence_days=int(reset_after_days))
    frozen, burn_in = states.dormant, states.burn_in
    joined = processed & ~frozen
    scored = processed & ~burn_in               # the windows whose scores are written
    placed = scored if config.recent is None else processed         # the windows standing against their peers
    dense = reference.dense()
    cells = reference.cells
    codes, years = reference.codes_of(days.participant_id)
    row_codes = cells.row_codes(np.repeat(codes[None, :], n, axis=0), np.repeat(years[None, :], n, axis=0), numbers)
    steps, step_levels = cells.steps(row_codes)
    day_index = np.full(n, -1, dtype="int64")
    if len(dense.dates):
        at = np.clip(np.searchsorted(dense.dates, numbers), 0, len(dense.dates) - 1)
        day_index = np.where((dense.dates[at] == numbers) & placed, at, -1)
    kinds, membership = _domain_layout(config)
    n_features, n_domains = len(names), len(config.domains)
    f_cols = slice(0, n_features)
    d_cols = slice(n_features, n_features + n_domains)
    y_cols = slice(n_features + n_domains, n_features + n_domains + len(scorer_mod.TOP_M))
    common = {"min_people": int(config.min_people), "pooled_cell": cells.pooled_cell, "k_cols": len(cells.columns)}

    def against(values, cols, periods):
        return _standardise(values, day_index, steps, step_levels, dense.median[:, :, cols], dense.mad[:, :, cols],
                            dense.count[:, :, cols], periods=periods, **common)

    x = np.where(placed[:, None], x, np.nan)
    z_f, level_f = against(x, f_cols, _periods(names))
    if config.recent is not None:
        if levels is not None:
            unread = np.full((n, len(reference.statistics) - n_features), -1, dtype="int64")
            _add_levels(levels, reference.statistics, np.concatenate([level_f, unread], axis=1), cells)
        return _recent_tables(days, numbers, ndtr(z_f[:, 0]), states, processed=processed, scored=scored, config=config)
    q, raw = _chain(z_f, kinds, membership)
    z_d, level_d = against(raw, d_cols, np.full(n_domains, np.nan))
    domain_q = ndtr(z_d)
    daily = _daily(domain_q)
    z, level_y = against(daily, y_cols, np.full(len(scorer_mod.TOP_M), np.nan))
    if levels is not None:
        _add_levels(levels, reference.statistics, np.concatenate([level_f, level_d, level_y], axis=1), cells)
    return scorer_mod._tables(days, processed=processed, joined=joined, frozen=frozen,
                              burn_in=burn_in, daily=daily, z=z, q=q, dom_dir=domain_q,
                              member_q=np.zeros((1, n, n_features)), names=names,
                              domain_names=[d for d, _ in config.domains], members=[(MODEL_KEY, MODEL_KEY)])


def _recent_tables(days, numbers: np.ndarray, places: np.ndarray, states: scorer_mod.WindowStates, *,
                   processed: np.ndarray, scored: np.ndarray, config: Config) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The recent form's two tables (module docstring), as ``recent_change.score_person`` writes its own: the average
    place under the feature, and the score, in the feature's direction, as the domain's and the daily one.

    Raises
    ------
    ValueError
        Windows that are not consecutive days: the recent days are counted in calendar days.
    """
    n = len(days)
    if n and (np.diff(numbers) != 1).any():
        raise ValueError(f"{MODEL_KEY}: the person's windows are not consecutive days, and the recent days are counted "
                         "in calendar days")
    (feature,), ((domain, _),) = config.features, config.domains
    average = change.recent_average(places, processed, change.learned_since(states),
                                    recent_days=config.recent.recent_days, min_recent=config.recent.min_recent)
    average = np.where(scored, average, np.nan)
    score = 1.0 - average if dict(config.direction)[feature] == "low" else average
    m = len(scorer_mod.TOP_M)
    daily = np.full((n, m), np.nan)
    daily[:, 0] = score
    return scorer_mod._tables(days, processed=processed, joined=processed & ~states.dormant, frozen=states.dormant,
                              burn_in=states.burn_in, daily=daily, z=np.full((n, m), np.nan), q=average[:, None],
                              dom_dir=score[:, None], member_q=np.zeros((1, n, 1)), names=[feature],
                              domain_names=[domain], members=[(MODEL_KEY, MODEL_KEY)])


# --- fitting, reading, pricing ---------------------------------------------------------------------------------------


def table_paths(root: paths.StorePath, reference_id: str) -> tuple[paths.StorePath, paths.StorePath]:
    """The table's and its record's paths: ``<root>/normalisation/novelty_population_reference/pr-<h16>.{parquet,json}``."""
    base = paths.join(root, paths.NORMALISATION_DIRNAME, DIRNAME)
    return paths.join(base, f"{reference_id}.parquet"), paths.join(base, f"{reference_id}.json")


def read(root: paths.StorePath, reference_id: str, *, settings: t.Mapping[str, t.Any] | None = None,
         filesystem=None) -> tuple[pd.DataFrame, dict[str, t.Any]] | None:
    """The table and its record when both are on the root (the record is written last, so a table without one is no
    table); ``None`` otherwise.

    Raises
    ------
    ValueError
        A record naming another id, or other settings than ``settings``: never served for something else.
    """
    table_path, record_path = table_paths(root, reference_id)
    if not paths.exists(record_path, filesystem) or not paths.exists(table_path, filesystem):
        return None
    record = json.loads(paths.read_text(record_path, filesystem))
    if record.get("id") != reference_id or (settings is not None and record.get("settings") != dict(settings)):
        raise ValueError(f"{record_path} holds the population reference {record.get('id')!r} under "
                         f"{record.get('settings')!r}, not {reference_id!r} under {dict(settings or {})!r}")
    return _typed(pd.read_parquet(io.BytesIO(paths.read_bytes(table_path, filesystem)))), record


def plan_read(root: paths.StorePath, *, settings: t.Mapping[str, t.Any], split: str, epoch_length_s: int,
              filesystem=None):
    """Whom a fit reads (``peers.plan``): every shard holding a person of the field's ``people`` sets."""
    from riseup.models.novelty import peers

    return peers.plan(root, split=split, sets=settings["people"], epoch_length_s=int(epoch_length_s),
                      filesystem=filesystem)


def price(root: paths.StorePath, plan_, *, epoch_length_s: int, filesystem=None) -> int | None:
    """The bytes a fit reads (``peers.price``); ``None`` when a table could not be priced."""
    from riseup.models.novelty import peers

    return peers.price(root, plan_, epoch_length_s=int(epoch_length_s), filesystem=filesystem)


def cell_columns(settings: t.Mapping[str, t.Any]) -> tuple[list[str], list[str]]:
    """``(columns, numeric)``: the participants columns the cells read, and those read as numbers (``quantiles``,
    ``age``), as ``peers.covariates`` takes them."""
    columns = [c["column"] for c in settings["cells"]]
    numeric = [c["column"] for c in settings["cells"] if c["kind"] in ("quantiles", "age")]
    return columns, numeric


def covariates_of(root: paths.StorePath, people: t.Sequence[str], settings: t.Mapping[str, t.Any], *,
                  filesystem=None) -> pd.DataFrame:
    """``peers.covariates`` of ``people`` over the cell columns (a label column refused there)."""
    from riseup.models.novelty import peers

    columns, numeric = cell_columns(settings)
    return peers.covariates(root, list(people), columns, numeric=numeric, filesystem=filesystem)


def fit_or_reuse(root: paths.StorePath, *, reference_identity: t.Mapping[str, t.Any], config: Config, split: str,
                 split_id: str, canonical_build_id: str | None, unit: t.Mapping[str, int],
                 day: t.Mapping[str, t.Any], workers: int | None = None, filesystem=None,
                 progress: bool = True) -> tuple[pd.DataFrame, dict[str, t.Any]]:
    """The table ``reference_identity`` names (:func:`identity`): read when the root holds it, else fitted and written,
    the table first and its record last. Returns ``(table, record)``.

    Raises
    ------
    ValueError
        The peers read are not the people the identity's fingerprint names (the split or the store moved).
    """
    from riseup.models.novelty import peers

    reference_id = str(reference_identity["id"])
    settings = settings_of(reference_identity)
    held = read(root, reference_id, settings=settings, filesystem=filesystem)
    if held is not None:
        return held
    started = time.perf_counter()
    plan_ = plan_read(root, settings=settings, split=split, epoch_length_s=int(unit["epoch_length_s"]),
                      filesystem=filesystem)
    fingerprint = runs.people_fingerprint(plan_.people)
    if fingerprint != reference_identity["people_fingerprint"]:
        raise ValueError(f"the population reference {reference_id} names the peers {reference_identity['people_fingerprint']}"
                         f", and the split's {list(plan_.sets)} people the store holds are {fingerprint}")
    peer_days = peers.read(root, plan_, unit=unit, day=day, workers=workers, filesystem=filesystem,
                           progress=progress)
    read_seconds = time.perf_counter() - started
    covariates = covariates_of(root, peer_days.people, settings, filesystem=filesystem)
    table, part = fit_table(peer_days, covariates, settings=settings, config=config, progress=progress,
                            split_cut_points=reference_identity.get("split_cut_points"))
    columns, _ = cell_columns(settings)
    record = {
        "id": reference_id, "settings": settings, "split": split, "split_id": split_id,
        "canonical_build_id": canonical_build_id,
        "unit": {k: int(unit[k]) for k in ("epoch_length_s", "day_start_hour", "min_worn_hours")}, "day": dict(day),
        "features": list(config.features), "domains": [[d, list(fs)] for d, fs in config.domains],
        "direction": dict(config.direction), "log_features": list(config.log_features),
        "min_people": int(config.min_people), "participants_columns": columns,
        "people": ("the split's " + " and ".join(plan_.sets) + " people the epochs store holds, every shard holding "
                   "one; never scored in a state task, and no label of theirs read"),
        "in_sample": IN_SAMPLE, "shards": None if plan_.shards is None else list(plan_.shards),
        "n_shards_available": plan_.n_shards_available, "n_peers_planned": len(plan_.people),
        "people_fingerprint": fingerprint, "read_seconds": round(read_seconds, 3),
        "peak_rss_bytes": runs.peak_rss_bytes(), **part,
    }
    table_path, record_path = table_paths(root, reference_id)
    paths.mkdir(paths.parent(table_path), filesystem)
    buffer = io.BytesIO()
    table.to_parquet(buffer, index=False)
    paths.write_bytes(table_path, buffer.getvalue(), filesystem)
    paths.write_bytes(record_path, json.dumps(record, indent=2, sort_keys=True).encode("utf-8"), filesystem)
    return table, record

