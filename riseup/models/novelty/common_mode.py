"""The common-mode term: the
population's same-day change, subtracted.

A per-person detector compares each day with the person's own past, so a change everyone shows on the same dates --
a season, a holiday, the 2020 lockdown -- looks unusual in everyone at once: it spends false alarms on cold days and
can mask or mimic a start. The **common-mode term** is that shared change, measured on people the detector never
scores (the **peers**, ``models.novelty.peers``), and taken off each scored person's features before the detector sees
them. The term reads no label and no ``pretrain_held_out`` person: a state task scores only ``pretrain_held_out``
people, so the selection people stay unfitted, and a stream model still fits nothing across people
(``ModelSpec.fits_across_people`` false).

**Two forms**, told apart by their keys (:func:`form`); every key of each is required (:func:`check_field`):

- the **trailing** form (:data:`FIELDS`): each sampled ``pretrain_fit`` person's **deviation** on window date D is
  their value less the median of their own previous ``trailing_windows`` eligible windows (``StreamDays.scored``),
  formed when at least half of those hold a value; the term is the median of the deviations over people. Under a pure
  season *s* the term is *s*(D) − *s̄*(D), the season less its average over the trailing windows, so a scored person
  keeps that average: about 90 % of an annual cycle's swing, six weeks late, which a long reference does not cancel.
- the **annual** form (:data:`ANNUAL_FIELDS`): the deviation on D is the value less the median of the person's
  eligible windows dated D − ``frame_days`` to D − 1 that hold a value, formed when at least half of ``frame_days``
  calendar days do (calendar days, so the frame is season-balanced for an intermittent wearer), **each of those past
  values already adjusted by the term for its own date**. A full year averages the season out, so the term is the
  season less its annual mean and the adjusted features carry no season whatever the reference. The adjusted
  baseline keeps each peer's cleaned past at its own level, so a slow shared trend and a lasting shared shift stay
  removed (with a raw yearly baseline a trend β·t passes as a constant β·183 and a lasting shift returns after about
  six months). The cost: the dates are fitted in calendar order (:func:`annual_term`). Every peer of the named sets in
  every shard is read unless ``sample_shards`` asks for a sample.

For a circular feature (``day_features.CIRCULAR``) the median is the circular median (``forecasters.circular_median``)
and the deviation is wrapped to ± half a period, in both forms.

**The annual form's options.** ``log_features`` (for example total steps): deviations and term on log(1 + value), so a
season is removed as a proportion of each person's level; refused for a circular feature and for one that can be
negative (:data:`LOG_ADMISSIBLE`). ``strata``: null (pooled), or a numeric ``participants`` column cut into
``groups`` quantile bands at the peers' values (``peers.cut_points``, ``peers.band_of``). With ``"cuts": "split"``
beside ``groups``, the bands are the split's instead: the cut points its freeze record holds for the column
(``peers.split_cut_points``), so that a term follows the bands a study drew its split with; a split that records none,
or another number of them, is refused. Either way the cut points, and where they came from, are recorded. A band's
term is fitted from the band's peers, its baselines cleaned by the band's term; the **pooled** term (stratum ``all``)
is always fitted too, from every peer, cleaned by itself. A band and date with fewer than
``min_people`` deviations takes the pooled term on that date; a date where the pooled term too is below subtracts
nothing. The same fallbacks clean a peer's past days as adjust a scored person's (:class:`Adjustment`). The code names
no column and no cohort: the spec does.

**Online.** A deviation on D reads the person's windows up to D, cleaned by the terms of dates before D; the median
over people on D reads only those. So changing any data dated after D moves no term dated D or earlier, and no score
dated D or earlier (``tests/models/novelty/test_common_mode.py``, ``test_common_mode_annual.py``).

**The subtraction** (:func:`adjust`, :class:`Adjustment`; ``rounds.score_people``): each scored window's features, on
entry to the scorer, ``X' = X − term[D]``, wrapped into ``[0, period)`` for a circular feature, and
``exp(log(1 + X) − term[D]) − 1`` for a log feature; a date with no term subtracts nothing. A scored person takes their
band's term from their own value of the strata column, and the pooled term without one (counted in the record).
Everything after (forecasts, residuals, seeding, histories, the gate) is the scorer's, unchanged.

**The table** -- ``<root>/normalisation/novelty_common_mode/cm-<h16>.parquet`` (:data:`TERM_COLUMNS`: ``date``,
``feature``, ``stratum``, ``value``, ``n_people``; ``value`` null below ``min_people``) with ``cm-<h16>.json`` beside it
(the settings, the split's and the canonical build's ids, the shards read, the people's count and fingerprint, the
participants columns read, the cut points, where they came from and the peers per band, the counts of cells with and
without a term, and the fit's time and peak memory), written by this module alone, fitted once and reused
(:func:`fit_or_reuse`). The id hashes what decides the table (:func:`identity`): the settings, the features, the split,
the canonical build, the streamed day's unit, the experiment's ``day`` block and, with strata, the participants file's
fingerprint over the strata column, with the cut points' values where the split gives them (the split's id does not
hash them). A rung's inputs carry ``{"id": "cm-<h16>", <the settings>}``
(``models.novelty.experiment.stream_inputs``), so an experiment without the field keeps every id it had.

**Cost** (annual form). The peers' days are read whole (``peers.read``: four bytes per peer, day and feature,
gigabytes for a large cohort); each feature is then fitted on its own, in at most ``workers``
processes, each receiving only that feature's column and the person and day numbers, and holding two rings of the
last ``frame_days`` cleaned values per peer (``(peers, frame_days)`` float32, ``4 × peers × frame_days`` bytes each).
"""

from __future__ import annotations

import concurrent.futures
import dataclasses
import io
import json
import math
import time
import typing as t
import warnings

import numpy as np
import pandas as pd
from tqdm.auto import tqdm

from riseup.models.io import runs
from riseup.models.novelty import forecasters
from riseup.models.novelty import peers as peers_mod
from riseup.preprocessing import schema
from riseup.preprocessing.io import paths, processes
from riseup.preprocessing.outcomes import splits as split_rules
from riseup.preprocessing.windowing import stream
from riseup.preprocessing.windowing.features import day as day_features

__all__ = [
    "ALL",
    "ANNUAL_FIELDS",
    "Adjustment",
    "DIRNAME",
    "FIELDS",
    "LOG_ADMISSIBLE",
    "PEOPLE",
    "TERM_COLUMNS",
    "adjust",
    "adjustment",
    "annual_term",
    "banded_columns",
    "check_field",
    "check_log_features",
    "check_log_values",
    "deviations",
    "fit",
    "fit_or_reuse",
    "form",
    "identity",
    "people_statement",
    "plan_read",
    "price",
    "read",
    "sample_shards",
    "settings_of",
    "strata_of",
    "term",
    "term_paths",
    "wide",
]

#: The trailing form's keys, every one required when the field is given.
FIELDS: tuple[str, ...] = ("people", "sample_shards", "seed", "trailing_windows", "min_people")
#: The annual form's keys, every one required.
ANNUAL_FIELDS: tuple[str, ...] = ("people", "frame_days", "strata", "log_features", "min_people", "sample_shards",
                                  "seed")
#: Whom the trailing form may be fitted on: the split's ``pretrain_fit`` people, never scored in a state task.
#: The annual form names a list of sets (``peers.check_sets``).
PEOPLE: tuple[str, ...] = (split_rules.PRETRAIN_FIT,)
#: Where the tables live, under the root's ``normalisation/`` (``paths.NORMALISATION_DIRNAME``).
DIRNAME: str = "novelty_common_mode"
#: The table's columns: the window date, the feature, the stratum (:data:`ALL` or a band's number as text), the term
#: (null below ``min_people``) and the people behind it.
TERM_COLUMNS: tuple[str, ...] = ("date", "feature", "stratum", "value", "n_people")
#: The pooled stratum: every peer. The trailing form writes only it.
ALL: str = "all"
#: The features a log term may be taken on: those that cannot be negative by their definition
#: (``windowing/features/day``: step and hour counts, heart rates, minutes asleep and awake, the L5 start's hours since
#: the window's start). Not the circular feature, nor the sleep times measured from the window's start (negative before
#: it), nor ``hr_activity_adj`` (a heart rate less an activity slope).
LOG_ADMISSIBLE: tuple[str, ...] = ("steps_total", "worn_hours", "hr_waking_mean", "hr_sleep_min", "l5_start", "TST",
                                   "WASO", "hr_sleep_rest")

_PID = schema.PARTICIPANT_ID_COLUMN
_DAY = np.timedelta64(1, "D")
#: Each peer's ring holds this dtype: the cleaned values a baseline is the median of.
_RING_DTYPE = "float32"
#: The rows of one date whose baselines are taken at once (:func:`_baselines`): it bounds a date's temporaries
#: (a few hundred MB for the circular median) whatever the cohort's rows per date; each row's median is its own, so the
#: chunk moves no value.
_CHUNK_ROWS = 2048


def form(settings: t.Mapping[str, t.Any]) -> str:
    """``"trailing"`` (the field holds ``trailing_windows``) or ``"annual"`` (it holds ``frame_days``)."""
    return "annual" if "frame_days" in settings else "trailing"


def _whole(value: t.Any) -> bool:
    return not isinstance(value, bool) and isinstance(value, int)


def check_field(value: t.Any) -> dict[str, t.Any]:
    """The experiment's ``common_mode`` field, checked for its form (module docstring): exactly one of
    ``trailing_windows`` (every key of :data:`FIELDS`, returned in that order) and ``frame_days`` (every
    key of :data:`ANNUAL_FIELDS`).

    Raises
    ------
    ValueError
        Both forms' keys, a missing or unknown key, ``people`` not in :data:`PEOPLE` (trailing) or not
        ``peers.check_sets``' form (annual), a count that is not a whole number in its range, a malformed ``strata``,
        a ``log_features`` name outside ``day_features.ALL_FEATURES`` or not in :data:`LOG_ADMISSIBLE`, or ``seed``
        given without ``sample_shards`` or the reverse.
    """
    if isinstance(value, dict) and "trailing_windows" in value and "frame_days" in value:
        raise ValueError("common_mode holds exactly one of trailing_windows (the trailing form) and frame_days (the "
                         f"annual form), got {value!r}")
    if isinstance(value, dict) and "frame_days" in value:
        return _check_annual(value)
    if not isinstance(value, dict) or set(value) != set(FIELDS):
        raise ValueError(f"common_mode is {{{', '.join(repr(k) + ': ...' for k in FIELDS)}}}, every key required (each "
                         f"decides the term), got {value!r}")
    if value["people"] not in PEOPLE:
        raise ValueError(f"common_mode.people is one of {list(PEOPLE)} (never scored in a state task), got "
                         f"{value['people']!r}")
    for key in ("sample_shards", "trailing_windows", "min_people"):
        n = value[key]
        if isinstance(n, bool) or not isinstance(n, int) or n < 1:
            raise ValueError(f"common_mode.{key} is a positive whole number, got {n!r}")
    if value["trailing_windows"] < 2:
        raise ValueError(f"common_mode.trailing_windows is at least 2 (half of them must hold a value), got "
                         f"{value['trailing_windows']!r}")
    if isinstance(value["seed"], bool) or not isinstance(value["seed"], int):
        raise ValueError(f"common_mode.seed is a whole number, got {value['seed']!r}")
    return {k: value[k] for k in FIELDS}


def _check_annual(value: dict) -> dict[str, t.Any]:
    if set(value) != set(ANNUAL_FIELDS):
        raise ValueError(f"common_mode (the annual form) is {{{', '.join(repr(k) + ': ...' for k in ANNUAL_FIELDS)}}}, "
                         f"every key required (each decides the term), got {value!r}")
    try:
        people = peers_mod.check_sets(value["people"])
    except ValueError as error:
        raise ValueError(f"common_mode.people: {error}") from error
    if not _whole(value["frame_days"]) or value["frame_days"] < 2:
        raise ValueError(f"common_mode.frame_days is a whole number of calendar days, at least 2 (half of them must "
                         f"hold a value), got {value['frame_days']!r}")
    strata = value["strata"]
    if strata is not None:
        if not isinstance(strata, dict) or set(strata) - {"cuts"} != {"column", "groups"}:
            raise ValueError(f"common_mode.strata is null or {{'column': <a participants column>, 'groups': <bands>}}, "
                             f"with 'cuts': {peers_mod.CUTS_FROM_SPLIT!r} for the bands the split records, got "
                             f"{strata!r}")
        if not isinstance(strata["column"], str) or not strata["column"]:
            raise ValueError(f"common_mode.strata.column names a participants column, got {strata['column']!r}")
        if not _whole(strata["groups"]) or strata["groups"] < 2:
            raise ValueError(f"common_mode.strata.groups is a whole number of bands, at least 2, got "
                             f"{strata['groups']!r}")
        # ``cuts`` is kept only where given, so a term without it keeps its id.
        cuts = {"cuts": peers_mod.check_cuts(strata["cuts"], field="common_mode.strata.cuts")} \
            if "cuts" in strata else {}
        strata = {"column": strata["column"], "groups": int(strata["groups"]), **cuts}
    logs = check_log_features(value["log_features"], field="common_mode.log_features")
    if not _whole(value["min_people"]) or value["min_people"] < 1:
        raise ValueError(f"common_mode.min_people is a positive whole number, got {value['min_people']!r}")
    sample, seed = value["sample_shards"], value["seed"]
    if sample is not None and (not _whole(sample) or sample < 1):
        raise ValueError(f"common_mode.sample_shards is null (every shard holding a peer) or a positive whole number, "
                         f"got {sample!r}")
    if (sample is None) != (seed is None) or (seed is not None and not _whole(seed)):
        raise ValueError(f"common_mode.seed is null exactly when sample_shards is, and a whole number otherwise, got "
                         f"sample_shards {sample!r} and seed {seed!r}")
    return {"people": people, "frame_days": int(value["frame_days"]), "strata": strata, "log_features": logs,
            "min_people": int(value["min_people"]), "sample_shards": sample, "seed": seed}


def check_log_features(value: t.Any, *, field: str) -> list[str]:
    """A ``log_features`` list, checked: distinct names of ``day_features.ALL_FEATURES``, each in
    :data:`LOG_ADMISSIBLE`, returned in ``ALL_FEATURES`` order. The one rule for which features may be taken on
    log(1 + value), read by the annual term's field and the population comparator's
    (``population_reference.check_field``), so the two cannot disagree; ``field`` names the field in the error.

    Raises
    ------
    ValueError
        Not a list of distinct names, a name outside ``day_features.ALL_FEATURES``, or one outside
        :data:`LOG_ADMISSIBLE` (it can be negative, or it is circular).
    """
    if not isinstance(value, (list, tuple)) or not all(isinstance(f, str) for f in value) \
            or len(set(value)) != len(value):
        raise ValueError(f"{field} is a list of distinct day features, got {value!r}")
    unknown = sorted(set(value) - set(day_features.ALL_FEATURES))
    if unknown:
        raise ValueError(f"{field} names {unknown}, not features of {list(day_features.ALL_FEATURES)}")
    refused = sorted(set(value) - set(LOG_ADMISSIBLE))
    if refused:
        raise ValueError(f"{field}: {refused} can be negative or is circular, so log(1 + value) does not apply; it may "
                         f"name {list(LOG_ADMISSIBLE)}")
    return [f for f in day_features.ALL_FEATURES if f in value]


def settings_of(term_identity: t.Mapping[str, t.Any]) -> dict[str, t.Any]:
    """The settings an identity (:func:`identity`) carries beside its id, by their form's keys."""
    keys = ANNUAL_FIELDS if form(term_identity) == "annual" else FIELDS
    return {k: term_identity[k] for k in keys}


def banded_columns(settings: t.Mapping[str, t.Any]) -> list[dict[str, t.Any]]:
    """The participants columns the term bands people by, as ``peers.split_cut_points`` reads them: its ``strata``, or
    none (pooled, or the trailing form)."""
    strata = settings.get("strata")
    return [] if strata is None else [dict(strata)]


def people_statement(settings: t.Mapping[str, t.Any]) -> str:
    """Whom the term is fitted on, in words, for the records."""
    if form(settings) == "trailing":
        return "the split's pretrain_fit people in the shards read, every one of them; never scored in a state task"
    sets = " and ".join(settings["people"])
    shards = "every shard holding one" if settings["sample_shards"] is None else \
        f"{settings['sample_shards']} sampled shards"
    return f"the split's {sets} people ({shards}), every one of them; never scored in a state task, no label read"


def identity(settings: t.Mapping[str, t.Any], *, split_id: str, canonical_build_id: str | None,
             unit: t.Mapping[str, int], day: t.Mapping[str, t.Any], participants_fingerprint: str | None = None,
             split_cut_points: t.Mapping[str, t.Sequence[float]] | None = None) -> dict[str, t.Any]:
    """``{"id": "cm-<h16>", <the settings>}``: what a rung's learner inputs carry (module docstring). A term banded at
    the split's cut points also carries them, ``"split_cut_points": {<column>: [...]}`` (``peers.hashed_cut_points``),
    and :func:`fit_or_reuse` bands the peers at those very values.

    ``unit`` is the streamed day's ``epoch_length_s``, ``day_start_hour`` and ``min_worn_hours``; ``day`` the
    experiment's ``day`` block. The hash is the run store's one rule (``runs.h16``), over the settings, the features,
    the split, the canonical build, the unit and the day block; with strata, the participants file's fingerprint over
    the strata column (``peers.covariates_fingerprint``) joins them, and so do the split's cut points
    (``peers.split_cut_points``) where the strata ask for them.

    Raises
    ------
    ValueError
        Strata without a fingerprint, or a fingerprint without strata: the id would not say which file banded the
        peers, or would hash a file nothing reads; the split's cut points likewise.
    """
    stratified = form(settings) == "annual" and settings.get("strata") is not None
    if stratified != (participants_fingerprint is not None):
        raise ValueError("a common-mode term with strata hashes the participants file's fingerprint over the strata "
                         "column, and one without strata none")
    content = {"settings": dict(settings), "features": list(day_features.ALL_FEATURES), "split_id": split_id,
               "canonical_build_id": canonical_build_id,
               "unit": {k: int(unit[k]) for k in ("epoch_length_s", "day_start_hour", "min_worn_hours")},
               "day": dict(day)}
    if participants_fingerprint is not None:
        content["participants_fingerprint"] = participants_fingerprint
    recorded = peers_mod.hashed_cut_points(banded_columns(settings), split_cut_points)
    return {"id": f"cm-{runs.h16({**content, **recorded})}", **dict(settings), **recorded}


def term_paths(root: paths.StorePath, cm_id: str) -> tuple[paths.StorePath, paths.StorePath]:
    """The table's and its record's paths: ``<root>/normalisation/novelty_common_mode/cm-<h16>.{parquet,json}``."""
    base = paths.join(root, paths.NORMALISATION_DIRNAME, DIRNAME)
    return paths.join(base, f"{cm_id}.parquet"), paths.join(base, f"{cm_id}.json")


def sample_shards(shard_index: pd.DataFrame | None, peers: t.Collection[str], *, n: int, seed: int) -> list[int] | None:
    """The shards a sample reads (module docstring): ``n`` of those holding one of ``peers``, evenly
    spaced in shard order from a phase the seed draws; every one when the store holds ``n`` or fewer. ``None`` for a
    single-file store (no shard index): its peers are read whole.

    Shard order tracks ``participant_id`` and so, in some stores, enrolment (``io/budget.select_shards``): an evenly
    spaced sample spans the store as the whole does, and the seed moves which shards stand for each stretch."""
    if shard_index is None:
        return None
    mine = set(map(str, peers))
    holding = sorted({int(s) for s in shard_index.loc[shard_index[_PID].astype(str).isin(mine), "shard_idx"]})
    if len(holding) <= n:
        return holding
    phase = int(runs.h16({"common_mode_seed": int(seed)}), 16) / 16 ** 16       # in [0, 1), from the seed
    return sorted({holding[int(math.floor((k + phase) * len(holding) / n))] for k in range(n)})


# --- the trailing form ----------------------------------------------------------------------------------------------


def deviations(days: stream.StreamDays, features: pd.DataFrame, *,
               trailing_windows: int) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """One person's deviations under the trailing form (module docstring), per feature: ``(day numbers,
    deviations)`` of each eligible window with a value and a reference. Pure.

    The reference of an eligible window is the median of the person's previous ``trailing_windows`` eligible windows'
    values, formed when at least half of them (rounded up) hold one; for a circular feature
    (``day_features.CIRCULAR``) the circular median, and the deviation wrapped to ± half a period.
    """
    eligible = np.asarray(days.scored, dtype=bool)
    numbers = days.dates.values.astype("datetime64[D]").astype("int64")[eligible]
    need = int(math.ceil(trailing_windows / 2))
    out: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for name in features.columns:
        values = features[name].to_numpy(dtype="float64")[eligible]
        period = day_features.CIRCULAR.get(name)
        if period is None:
            reference = pd.Series(values).rolling(trailing_windows, min_periods=need).median().shift(1).to_numpy()
            gap = values - reference
        else:
            gap = np.full(values.shape, np.nan)
            present = ~np.isnan(values)
            counts = np.concatenate([[0], np.cumsum(present)])
            for i in range(len(values)):
                lo = max(0, i - trailing_windows)
                if np.isnan(values[i]) or counts[i] - counts[lo] < need:
                    continue
                centre = forecasters.circular_median(values[lo:i], period)
                gap[i] = float(forecasters.wrap(np.array([values[i] - centre]), period)[0])
        keep = ~np.isnan(gap)
        out[str(name)] = (numbers[keep].astype("int32"), gap[keep])
    return out


def term(parts: t.Iterable[t.Mapping[str, tuple[np.ndarray, np.ndarray]]], *, min_people: int) -> pd.DataFrame:
    """The trailing form's term from people's deviations (each part one person's or more, :func:`deviations`' form):
    per feature and window date, the median over people and their count; ``value`` null where fewer than
    ``min_people``; stratum :data:`ALL`. Pure."""
    by_feature: dict[str, tuple[list, list]] = {}
    for part in parts:
        for name, (numbers, gaps) in part.items():
            held = by_feature.setdefault(name, ([], []))
            held[0].append(np.asarray(numbers, dtype="int64"))
            held[1].append(np.asarray(gaps, dtype="float64"))
    frames = []
    for name in [f for f in day_features.ALL_FEATURES if f in by_feature] + sorted(set(by_feature)
                                                                                   - set(day_features.ALL_FEATURES)):
        numbers, gaps = (np.concatenate(v) if v else np.zeros(0) for v in by_feature[name])
        if not len(numbers):
            continue
        grouped = pd.Series(gaps).groupby(numbers, sort=True)
        median, count = grouped.median(), grouped.size()
        frames.append(pd.DataFrame({"date": median.index.to_numpy().astype("datetime64[D]").astype("datetime64[ns]"),
                                    "feature": name, "stratum": ALL,
                                    "value": np.where(count.to_numpy() >= int(min_people), median.to_numpy(), np.nan),
                                    "n_people": count.to_numpy().astype("int64")}))
    if not frames:
        return _empty()
    return _typed(pd.concat(frames, ignore_index=True))


def _empty() -> pd.DataFrame:
    return _typed(pd.DataFrame({c: [] for c in TERM_COLUMNS}))


def _typed(frame: pd.DataFrame) -> pd.DataFrame:
    return frame.astype({"date": "datetime64[ns]", "feature": "string", "stratum": "string", "value": "float64",
                         "n_people": "int64"})[list(TERM_COLUMNS)].reset_index(drop=True)


# --- the annual form ------------------------------------------------------------------------------------------------


def _ranks(values: np.ndarray, queries: np.ndarray, side: str) -> np.ndarray:
    """``numpy.searchsorted(values, queries, side)`` for ascending ``values`` and ascending ``queries``, by one stable
    merge of the two runs (timsort merges two sorted runs in linear time): with ``"left"`` the queries go first, so a
    query sorts before the values equal to it; with ``"right"`` after."""
    n = len(queries)
    if side == "left":
        order = np.argsort(np.concatenate([queries, values]), kind="stable")
        where = np.flatnonzero(order < n)
    else:
        order = np.argsort(np.concatenate([values, queries]), kind="stable")
        where = np.flatnonzero(order >= len(values))
    return where - np.arange(n)


def _circular_medians(rows: np.ndarray, period: float) -> np.ndarray:
    """Each row's circular median: ``forecasters.circular_median``'s rule (the observed value with the least summed
    circular distance to the row's values, the smallest on a tie, a tie being summed distances within
    ``forecasters.tie_margin`` of the least; NaN ignored), vectorised over rows by one sort and prefix sums. Every row
    holds at least one value.

    For a candidate *c* among a row's sorted values, a value within half a period of *c* is at its linear distance and
    every other at the period less it, so the summed distance is four prefix-sum differences; the rows are laid end to
    end two periods apart, so one ranking finds each candidate's half-period neighbours inside its own row. The prefix
    sums restart at each row, so a sum's rounding is the row's own whatever the rows beside it."""
    v = np.mod(rows.astype("float64"), period)
    s = np.sort(v, axis=1)
    present = ~np.isnan(s)
    k = present.sum(axis=1)
    flat = s[present]
    row = np.repeat(np.arange(len(rows)), k)
    end = np.cumsum(k)
    start = end - k
    g = flat + row * (2.0 * period)
    csum = np.zeros((len(rows), s.shape[1] + 1))                       # NaN sorts last: a row's values come first
    csum[:, 1:] = np.cumsum(np.where(present, s, 0.0), axis=1)
    half = period / 2.0
    lo = _ranks(g, g - half, "left") - start[row]                      # positions inside the row from here on
    hi = _ranks(g, g + half, "right") - start[row]
    j = np.arange(len(flat)) - start[row]
    b = k[row]

    def upto(x: np.ndarray) -> np.ndarray:                             # the sum of the row's first x values
        return csum[row, x]

    cost = (flat * (j - lo) - (upto(j) - upto(lo))                     # within half a period, below: c − v
            + (upto(hi) - upto(j)) - flat * (hi - j)                   # within half a period, above: v − c
            + lo * (period - flat) + upto(lo)                          # further below: P − (c − v)
            + (b - hi) * (period + flat) - (upto(b) - upto(hi)))       # further above: P − (v − c)
    least = np.minimum.reduceat(cost, start)
    at = np.flatnonzero(cost <= least[row] + forecasters.tie_margin(b, period))
    of = row[at]                                                       # ascending: the first of each row is its pick
    first = at[np.concatenate([[True], of[1:] != of[:-1]])]
    return flat[first]


def _baselines(ring: np.ndarray, who: np.ndarray, need: int, period: float | None) -> tuple[np.ndarray, np.ndarray]:
    """The (circular) median of each of ``who``'s ring rows and whether it holds at least ``need`` values (NaN where
    not), :data:`_CHUNK_ROWS` rows at a time."""
    if len(who) <= _CHUNK_ROWS:
        return _row_medians(ring[who], need, period)
    parts = [_row_medians(ring[who[k:k + _CHUNK_ROWS]], need, period) for k in range(0, len(who), _CHUNK_ROWS)]
    return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])


def _row_medians(ring_rows: np.ndarray, need: int, period: float | None) -> tuple[np.ndarray, np.ndarray]:
    """Each ring row's (circular) median over its values and whether it holds at least ``need`` of them (NaN where
    not). The linear median is ``numpy.nanmedian``'s value (the mean of the two middle values of an even count),
    computed by one sort of the rows, NaN sorting last."""
    count = (~np.isnan(ring_rows)).sum(axis=1)
    ok = count >= need
    out = np.full(len(ring_rows), np.nan)
    if not ok.any():
        return out, ok
    rows, k = ring_rows[ok], count[ok]
    if period is None:
        ordered = np.sort(rows, axis=1)
        r = np.arange(len(rows))
        out[ok] = (ordered[r, (k - 1) // 2].astype("float64") + ordered[r, k // 2].astype("float64")) / 2.0
    else:
        out[ok] = _circular_medians(rows, period)
    return out, ok


def _gap(values: np.ndarray, centre: np.ndarray, period: float | None) -> np.ndarray:
    return values - centre if period is None else forecasters.wrap(values - centre, period)


def _cleaned(values: np.ndarray, shift: np.ndarray | float, period: float | None) -> np.ndarray:
    moved = values - shift
    return (moved if period is None else np.mod(moved, period)).astype(_RING_DTYPE)


def check_log_values(values: np.ndarray, name: str) -> None:
    """Refuse a negative value of a feature taken on log(1 + value) (NaN passes): a log feature cannot be negative by
    its definition (:data:`LOG_ADMISSIBLE`), so a negative value is a fault upstream, refused and never clipped. The
    one rule, read by the term's fit and subtraction and by the population comparator (``population_reference``).

    Raises
    ------
    ValueError
        A value below 0.
    """
    if np.any(np.asarray(values) < 0):                                  # NaN compares False
        raise ValueError(f"{name} is taken on log(1 + value), and it holds a negative value: a log feature cannot be "
                         "negative (common_mode.LOG_ADMISSIBLE)")


def _fit_feature(person: np.ndarray, day: np.ndarray, values: np.ndarray, *, n_people: int, bands: np.ndarray | None,
                 groups: int, frame_days: int, min_people: int, period: float | None, log: bool, name: str = "",
                 progress: bool = False) -> dict[str, t.Any]:
    """One feature's annual term through the dates in calendar order (module docstring). Pure but for its peak.

    ``person``, ``day`` and ``values`` are one feature's rows, sorted by day (``peers.PeerDays``); ``bands`` each
    person's band (``-1``: none), ``None`` without strata. Each peer has a ring of their last ``frame_days`` cleaned
    values, indexed by ``day % frame_days`` and cleared on each date before that date's values are written (a date
    without a row leaves NaN), one ring cleaned by the pooled term and, with strata, one by their band's.

    Returns
    -------
    dict
        ``first`` (the first day number), ``all_value``, ``all_n`` (per date from ``first``), ``band_value``,
        ``band_n`` (per date and band) and ``peak_rss_bytes`` (``runs.peak_rss_bytes``).
    """
    if log:
        check_log_values(values, name)
    need = int(math.ceil(frame_days / 2))
    if not len(day):
        return {"first": 0, "all_value": np.zeros(0), "all_n": np.zeros(0, "int64"),
                "band_value": np.zeros((0, groups)), "band_n": np.zeros((0, groups), "int64"),
                "peak_rss_bytes": runs.peak_rss_bytes()}
    first, last = int(day[0]), int(day[-1])
    n_dates = last - first + 1
    bounds = np.searchsorted(day, np.arange(first, last + 2), side="left")
    ring_all = np.full((n_people, frame_days), np.nan, dtype=_RING_DTYPE)
    ring_band = np.full((n_people, frame_days), np.nan, dtype=_RING_DTYPE) if groups else None
    all_value, all_n = np.full(n_dates, np.nan), np.zeros(n_dates, "int64")
    band_value, band_n = np.full((n_dates, groups), np.nan), np.zeros((n_dates, groups), "int64")
    for k in tqdm(range(n_dates), desc=f"term {name}", unit="date", disable=not progress, leave=False):
        slot = (first + k) % frame_days
        who, v = person[bounds[k]:bounds[k + 1]], values[bounds[k]:bounds[k + 1]].astype("float64")
        has = ~np.isnan(v)
        who, v = who[has], (np.log1p(v[has]) if log else v[has])
        centre, ok = _baselines(ring_all, who, need, period)
        gaps = _gap(v[ok], centre[ok], period)
        all_n[k] = len(gaps)
        pooled = 0.0
        if len(gaps) >= min_people:
            pooled = float(np.median(gaps))
            all_value[k] = pooled
        ring_all[:, slot] = np.nan
        ring_all[who, slot] = _cleaned(v, pooled, period)
        if groups:
            band = bands[who]
            inside = band >= 0
            b_who, b_v, b_band = who[inside], v[inside], band[inside]
            centre, ok = _baselines(ring_band, b_who, need, period)
            gaps, of = _gap(b_v[ok], centre[ok], period), b_band[ok]
            shift = np.full(groups, pooled)
            for g in range(groups):
                mine = gaps[of == g]
                band_n[k, g] = len(mine)
                if len(mine) >= min_people:
                    shift[g] = band_value[k, g] = float(np.median(mine))
            ring_band[:, slot] = np.nan
            ring_band[b_who, slot] = _cleaned(b_v, shift[b_band], period)
    return {"first": first, "all_value": all_value, "all_n": all_n, "band_value": band_value, "band_n": band_n,
            "peak_rss_bytes": runs.peak_rss_bytes()}


def _feature_frame(name: str, fitted: t.Mapping[str, t.Any], groups: int) -> pd.DataFrame:
    """One feature's rows of the table: per stratum, every date with at least one deviation."""
    dates = (np.arange(len(fitted["all_n"])) + int(fitted["first"])).astype("datetime64[D]").astype("datetime64[ns]")
    frames = []
    for stratum, value, count in [(ALL, fitted["all_value"], fitted["all_n"])] + [
            (str(g), fitted["band_value"][:, g], fitted["band_n"][:, g]) for g in range(groups)]:
        keep = count >= 1
        frames.append(pd.DataFrame({"date": dates[keep], "feature": name, "stratum": stratum, "value": value[keep],
                                    "n_people": count[keep]}))
    return pd.concat(frames, ignore_index=True)


def annual_term(days: peers_mod.PeerDays, *, bands: np.ndarray | None, groups: int, frame_days: int, min_people: int,
                log_features: t.Collection[str] = (), workers: int | None = 1,
                progress: bool = True) -> tuple[pd.DataFrame, dict[str, t.Any]]:
    """The annual term over the peers' days (module docstring): ``(table, cost)``.

    Each feature of ``days.features`` is fitted on its own (:func:`_fit_feature`), in at most ``workers`` processes at
    once, each sent only its column with the person and day numbers; ``workers`` 1 fits in this process. ``bands`` is
    each of ``days.people``' band (``peers.band_of``; ``-1`` for none), ``None`` with ``groups`` 0 for the pooled term
    alone. ``cost`` holds the seconds and the peak resident memory of this process and of the largest feature process.

    Raises
    ------
    ValueError
        ``bands`` not one per person, or a band outside ``0 .. groups − 1``.
    """
    if (bands is None) != (groups == 0):
        raise ValueError("bands are given exactly when groups is positive")
    if bands is not None:
        bands = np.asarray(bands, dtype="int64")
        if len(bands) != len(days.people) or np.any(bands >= groups) or np.any(bands < -1):
            raise ValueError(f"bands are one per person, each in -1 .. {groups - 1}")
    started = time.perf_counter()
    common = {"n_people": len(days.people), "bands": bands, "groups": int(groups), "frame_days": int(frame_days),
              "min_people": int(min_people)}
    names = list(days.features)
    n_workers = max(1, min(int(workers if workers is not None else processes.default_workers()), len(names)))

    def job(name: str) -> tuple[tuple, dict]:
        return ((days.person, days.day, days.column(name).copy()),
                {**common, "period": day_features.CIRCULAR.get(name), "log": name in set(log_features), "name": name})

    fitted: dict[str, dict] = {}
    bar = tqdm(total=len(names), desc="common-mode term", unit="feature", disable=not progress)
    try:
        if n_workers == 1:
            for name in names:
                args, kwargs = job(name)
                fitted[name] = _fit_feature(*args, **kwargs, progress=progress)
                bar.update(1)
        else:
            with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as pool:
                pending: dict[concurrent.futures.Future, str] = {}
                queue = list(names)
                while queue or pending:
                    while queue and len(pending) < n_workers:      # at most `workers` columns copied at once
                        name = queue.pop(0)
                        args, kwargs = job(name)
                        pending[pool.submit(_fit_feature, *args, **kwargs)] = name
                        del args
                    done, _ = concurrent.futures.wait(pending, return_when=concurrent.futures.FIRST_COMPLETED)
                    for future in done:
                        fitted[pending.pop(future)] = future.result()
                        bar.update(1)
    finally:
        bar.close()
    order = [f for f in day_features.ALL_FEATURES if f in fitted] + [f for f in names if f not in
                                                                      day_features.ALL_FEATURES]
    frames = [_feature_frame(name, fitted[name], int(groups)) for name in order]
    table = _typed(pd.concat(frames, ignore_index=True)) if frames else _empty()
    feature_peaks = [f["peak_rss_bytes"] for f in fitted.values() if f["peak_rss_bytes"] is not None]
    cost = {"fit_seconds": time.perf_counter() - started, "workers": n_workers,
            "peak_rss_bytes": {"parent": runs.peak_rss_bytes(),
                               "feature_process": max(feature_peaks) if feature_peaks and n_workers > 1 else None}}
    return table, cost


def _counts(table: pd.DataFrame) -> dict[str, t.Any]:
    """What the record counts of a term's table: cells with and without a term, per stratum; and, per band, the cells
    (feature, date) where the pooled term has a value and the band none (the band falls back to it), and those where
    neither has (nothing is subtracted)."""
    with_value = table["value"].notna()
    out: dict[str, t.Any] = {"n_cells": int(len(table)), "n_cells_with_term": int(with_value.sum()),
                             "n_cells_below_min_people": int((~with_value).sum()), "by_stratum": {}}
    for stratum, rows in table.groupby(table["stratum"].astype(str), sort=True):
        out["by_stratum"][str(stratum)] = {"n_cells": int(len(rows)),
                                           "n_cells_with_term": int(rows["value"].notna().sum())}
    pooled = table.loc[table["stratum"].astype(str) == ALL].set_index(["feature", "date"])["value"]
    bands = sorted(s for s in out["by_stratum"] if s != ALL)
    fallback = {}
    for stratum in bands:
        own = table.loc[table["stratum"].astype(str) == stratum].set_index(["feature", "date"])["value"]
        own = own.reindex(pooled.index)
        fallback[stratum] = {"n_cells_pooled": int((own.isna() & pooled.notna()).sum()),
                             "n_cells_without_term": int((own.isna() & pooled.isna()).sum())}
    out["band_fallbacks"] = fallback
    return out


# --- the subtraction --------------------------------------------------------------------------------------------------


def wide(table: pd.DataFrame, features: t.Sequence[str], *, stratum: str = ALL) -> pd.DataFrame:
    """One stratum's term as the scorer reads it: one row per window date, one column per feature of ``features``, NaN
    where the date has no term (fewer than ``min_people``, or no deviation at all; a feature no person has a deviation
    of is all NaN: nothing is subtracted from it). A table without a ``stratum`` column is the trailing form's,
    :data:`ALL` throughout.

    Raises
    ------
    ValueError
        A feature outside ``day_features.ALL_FEATURES``, which the term is fitted for.
    """
    unknown = sorted(set(features) - set(day_features.ALL_FEATURES))
    if unknown:
        raise ValueError(f"the common-mode term is fitted for {list(day_features.ALL_FEATURES)}, not {unknown}")
    if "stratum" in table.columns:
        table = table.loc[table["stratum"].astype(str) == str(stratum)]
    elif stratum != ALL:
        table = table.iloc[0:0]
    out = table.pivot(index="date", columns="feature", values="value")
    out.columns = out.columns.astype(str)
    return out.reindex(columns=list(features)).astype("float64").sort_index()


def adjust(features: pd.DataFrame, dates: pd.DatetimeIndex, term_wide: pd.DataFrame, *,
           log_features: t.Collection[str] = ()) -> pd.DataFrame:
    """``X' = X − term[D]`` for each window (module docstring), wrapped into ``[0, period)`` for a circular feature,
    ``exp(log(1 + X) − term[D]) − 1`` for one of ``log_features``; a date with no term subtracts nothing. ``features``
    is one person's :func:`day_features.day_features` frame, row-aligned with ``dates``. Pure: a new frame.

    Raises
    ------
    ValueError
        A feature the term has no column for, or a negative value of a log feature.
    """
    missing = sorted(set(features.columns) - set(term_wide.columns))
    if missing:
        raise ValueError(f"the common-mode term has no column for {missing}")
    shift = term_wide.reindex(pd.DatetimeIndex(dates))
    logs = set(log_features)
    out = features.copy()
    for name in features.columns:
        x = out[name].to_numpy(dtype="float64")
        s = shift[name].to_numpy(dtype="float64")
        if name in logs:
            check_log_values(x, str(name))
            out[name] = np.where(np.isnan(s), x, np.expm1(np.log1p(x) - s))
            continue
        moved = x - np.nan_to_num(s, nan=0.0)
        period = day_features.CIRCULAR.get(name)
        out[name] = moved if period is None else np.mod(moved, period)
    return out


@dataclasses.dataclass(frozen=True)
class Adjustment:
    """What a stream round subtracts (``rounds.StreamTask.common_mode``): each stratum's term, wide, and whose it is.

    Attributes
    ----------
    terms : mapping
        Stratum -> :func:`wide` frame (date × feature). A band's frame already falls back to the pooled term on a date
        the band is below ``min_people`` (:func:`adjustment`); :data:`ALL` always present.
    log_features : tuple of str
        The features subtracted on log(1 + value).
    stratum_of : mapping
        A scored person -> their stratum; a person absent takes :data:`ALL`.
    """

    terms: t.Mapping[str, pd.DataFrame]
    log_features: tuple[str, ...]
    stratum_of: t.Mapping[str, str]

    def __post_init__(self) -> None:
        if ALL not in self.terms:
            raise ValueError(f"an adjustment always holds the pooled term ({ALL!r})")
        unknown = sorted(set(self.stratum_of.values()) - set(self.terms))
        if unknown:
            raise ValueError(f"an adjustment has no term for the strata {unknown}")

    def apply(self, person: str, features: pd.DataFrame, dates: pd.DatetimeIndex) -> pd.DataFrame:
        """``person``'s features less their stratum's term (:func:`adjust`)."""
        return adjust(features, dates, self.terms[self.stratum_of.get(str(person), ALL)],
                      log_features=self.log_features)


def adjustment(table: pd.DataFrame, features: t.Sequence[str], *, groups: int = 0,
               log_features: t.Collection[str] = (), stratum_of: t.Mapping[str, str] | None = None) -> Adjustment:
    """The scored side of a term's table, narrowed to ``features``: the pooled frame and, for each of ``groups`` bands,
    the band's frame with the pooled term on every date the band has none (a band with no peer at all is the pooled
    term throughout). The trailing form is ``adjustment(table, features)``: the pooled frame alone, nothing logged."""
    pooled = wide(table, features)
    terms = {ALL: pooled}
    for g in range(int(groups)):
        own = wide(table, features, stratum=str(g))
        index = pooled.index.union(own.index)
        terms[str(g)] = own.reindex(index).combine_first(pooled.reindex(index))[list(features)]
    logs = tuple(f for f in day_features.ALL_FEATURES if f in set(log_features) and f in set(features))
    return Adjustment(terms=terms, log_features=logs, stratum_of=dict(stratum_of or {}))


def strata_of(root: paths.StorePath, people: t.Sequence[str], *, column: str, cuts: t.Sequence[float],
              filesystem=None) -> tuple[dict[str, str], int]:
    """The scored people's strata: each one's band from their own value of ``column`` (``peers.band_of`` at the term's
    cut points), :data:`ALL` without one. Returns ``(person -> stratum, the count without a value)``. Reads the
    participants file's ``column`` only (``peers.covariates``)."""
    held = peers_mod.covariates(root, people, [column], numeric=[column], filesystem=filesystem)
    bands = peers_mod.band_of(held[column].to_numpy(dtype="float64", na_value=np.nan), np.asarray(cuts, dtype="float64"))
    out = {str(p): (ALL if b < 0 else str(int(b))) for p, b in zip(held[_PID].astype(str), bands)}
    return out, int((bands < 0).sum())


# --- fitting, reading, pricing -------------------------------------------------------------------------------------


def plan_read(root, *, settings: t.Mapping[str, t.Any], split: str, epoch_length_s: int,
              filesystem=None) -> dict[str, t.Any]:
    """Whom a fit reads (``peers.plan``), as a mapping: ``shards`` (``None``: a single-file store),
    ``n_shards_available``, ``groups`` (the people per shard) and ``people``. The trailing form reads the
    ``pretrain_fit`` set's sampled shards; the annual form its ``people`` sets, every shard or its sample."""
    if form(settings) == "trailing":
        plan_ = peers_mod.plan(root, split=split, sets=[settings["people"]], epoch_length_s=epoch_length_s,
                               sample_shards=int(settings["sample_shards"]), seed=int(settings["seed"]),
                               filesystem=filesystem)
    else:
        plan_ = peers_mod.plan(root, split=split, sets=settings["people"], epoch_length_s=epoch_length_s,
                               sample_shards=settings["sample_shards"], seed=settings["seed"], filesystem=filesystem)
    return {"shards": None if plan_.shards is None else list(plan_.shards),
            "n_shards_available": plan_.n_shards_available, "groups": [list(g) for g in plan_.groups],
            "people": list(plan_.people), "plan": plan_}


def price(root, people: t.Collection[str], *, epoch_length_s: int, filesystem=None) -> int | None:
    """The bytes a trailing-form fit reads: a stream round's columns (``rounds.READS``) of the shards holding
    ``people``, from parquet footers; ``None`` when a table could not be priced. The annual form's is
    ``peers.price``."""
    from riseup.models.novelty import rounds

    per_table = rounds.price(root, people, epoch_length_s=epoch_length_s, filesystem=filesystem)
    return None if any(v is None for v in per_table.values()) else int(sum(per_table.values()))


def _fit_group(root, members: list[str], *, unit: t.Mapping[str, int], day: t.Mapping[str, t.Any],
               trailing_windows: int, filesystem) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """One shard's people: read once, each person's streamed days and features, their deviations, pooled."""
    from riseup.models.novelty import rounds

    tables = rounds._read(root, members, epoch_length_s=int(unit["epoch_length_s"]), filesystem=filesystem)
    epochs = {str(p): g for p, g in tables["epochs"].groupby(tables["epochs"][_PID].astype(str), sort=False)}
    nights = {str(p): g for p, g in tables["intervals"].groupby(tables["intervals"][_PID].astype(str), sort=False)}
    pooled: dict[str, tuple[list, list]] = {}
    for person in members:
        rows = epochs.get(person)
        if rows is None or rows.empty:
            continue
        days = stream.stream_windows(rows, nights.get(person), day_start_hour=int(unit["day_start_hour"]),
                                     min_worn_hours=int(unit["min_worn_hours"]),
                                     epoch_length_s=int(unit["epoch_length_s"]))
        frame = day_features.day_features(days, max_signal_value=day["max_signal_value"],
                                          hourly_wear_rule=day["hourly_wear_rule"], features=day_features.ALL_FEATURES)
        for name, (numbers, gaps) in deviations(days, frame, trailing_windows=trailing_windows).items():
            held = pooled.setdefault(name, ([], []))
            held[0].append(numbers)
            held[1].append(gaps)
    return {name: (np.concatenate(v[0]), np.concatenate(v[1])) for name, v in pooled.items()}


def fit(root, *, settings: t.Mapping[str, t.Any], read: t.Mapping[str, t.Any], unit: t.Mapping[str, int],
        day: t.Mapping[str, t.Any], workers: int | None = None, filesystem=None,
        progress: bool = True) -> pd.DataFrame:
    """The trailing form's term over the people ``read`` names (:func:`plan_read`), one shard's people to a process.
    Writes nothing."""
    groups = list(read["groups"])
    n_workers = max(1, min(int(workers if workers is not None else processes.default_workers()), max(1, len(groups))))
    kwargs = {"unit": dict(unit), "day": dict(day), "trailing_windows": int(settings["trailing_windows"]),
              "filesystem": filesystem}
    parts = []
    bar = tqdm(total=len(groups), desc="common-mode term", unit="shard", disable=not progress)
    try:
        if n_workers == 1:
            for members in groups:
                parts.append(_fit_group(root, members, **kwargs))
                bar.update(1)
        else:
            with concurrent.futures.ProcessPoolExecutor(max_workers=n_workers) as pool:
                futures = [pool.submit(_fit_group, root, members, **kwargs) for members in groups]
                for future in concurrent.futures.as_completed(futures):
                    parts.append(future.result())
                    bar.update(1)
    finally:
        bar.close()
    return term(parts, min_people=int(settings["min_people"]))


def fit_annual(root, *, settings: t.Mapping[str, t.Any], plan_: peers_mod.PeerPlan, unit: t.Mapping[str, int],
               day: t.Mapping[str, t.Any], workers: int | None = None, filesystem=None, progress: bool = True,
               split_cut_points: t.Mapping[str, t.Sequence[float]] | None = None
               ) -> tuple[pd.DataFrame, dict[str, t.Any]]:
    """The annual form's term over ``plan_``'s peers (module docstring): their days read (``peers.read``), their bands
    made (``peers.covariates``, ``peers.cuts_in_force``: over the plan's people, or at ``split_cut_points`` where the
    strata ask for the split's), each feature fitted (:func:`annual_term`). Writes nothing. Returns ``(table, facts)``:
    the facts the record holds (cut points and where they came from, peers per band and without a value, rows read,
    seconds, peaks)."""
    strata = settings["strata"]
    facts: dict[str, t.Any] = {"participants_columns": [] if strata is None else [strata["column"]],
                               "cut_points": None, "cut_points_from": None, "n_peers_by_band": None,
                               "n_peers_without_value": None}
    started = time.perf_counter()
    days = peers_mod.read(root, plan_, unit=unit, day=day, features=day_features.ALL_FEATURES, workers=workers,
                          filesystem=filesystem, progress=progress)
    facts["read_seconds"] = time.perf_counter() - started
    facts["n_rows"], facts["n_people_with_days"] = len(days), len(days.people)
    bands, groups = None, 0
    if strata is not None:
        column, groups = strata["column"], int(strata["groups"])
        held = peers_mod.covariates(root, plan_.people, [column], numeric=[column], filesystem=filesystem)
        values = held[column].to_numpy(dtype="float64", na_value=np.nan)
        cuts = peers_mod.cuts_in_force(strata, values, split_cut_points)
        of_plan = peers_mod.band_of(values, cuts)
        facts.update(cut_points=[float(c) for c in cuts], cut_points_from=peers_mod.cuts_from(strata),
                     n_peers_by_band={str(g): int((of_plan == g).sum()) for g in range(groups)},
                     n_peers_without_value=int((of_plan < 0).sum()))
        by_person = dict(zip(held[_PID].astype(str), of_plan))
        bands = np.array([by_person[p] for p in days.people], dtype="int64")
    table, cost = annual_term(days, bands=bands, groups=groups, frame_days=int(settings["frame_days"]),
                              min_people=int(settings["min_people"]), log_features=settings["log_features"],
                              workers=workers, progress=progress)
    facts.update(cost)
    return table, facts


def read(root, cm_id: str, *, settings: t.Mapping[str, t.Any] | None = None,
         filesystem=None) -> tuple[pd.DataFrame, dict[str, t.Any]] | None:
    """The table and its record when both are on the root (the record is written last, so a table without one is
    no table); ``None`` otherwise. A table written before strata existed (no ``stratum`` column) reads as
    :data:`ALL` throughout.

    Raises
    ------
    ValueError
        A record naming another id, or other settings than ``settings``: never served for something else.
    """
    table_path, record_path = term_paths(root, cm_id)
    if not paths.exists(record_path, filesystem) or not paths.exists(table_path, filesystem):
        return None
    record = json.loads(paths.read_text(record_path, filesystem))
    if record.get("id") != cm_id or (settings is not None and record.get("settings") != dict(settings)):
        raise ValueError(f"{record_path} holds the term {record.get('id')!r} under {record.get('settings')!r}, not "
                         f"{cm_id!r} under {dict(settings or {})!r}")
    table = pd.read_parquet(io.BytesIO(paths.read_bytes(table_path, filesystem)))
    if "stratum" not in table.columns:
        table["stratum"] = ALL
    return _typed(table), record


def fit_or_reuse(root, *, term_identity: t.Mapping[str, t.Any], split: str, split_id: str,
                 canonical_build_id: str | None, unit: t.Mapping[str, int], day: t.Mapping[str, t.Any],
                 workers: int | None = None, filesystem=None, progress: bool = True,
                 participants_fingerprint: str | None = None) -> tuple[pd.DataFrame, dict]:
    """The term ``term_identity`` names (:func:`identity`): read when the root holds it, else fitted and written, the
    table first and its record last. Returns ``(table, record)``. ``participants_fingerprint`` is the one the identity
    hashed (strata only), recorded; the split's cut points, where the strata ask for them, are the identity's own."""
    cm_id = str(term_identity["id"])
    settings = settings_of(term_identity)
    held = read(root, cm_id, settings=settings, filesystem=filesystem)
    if held is not None:
        return held
    plan = plan_read(root, settings=settings, split=split, epoch_length_s=int(unit["epoch_length_s"]),
                     filesystem=filesystem)
    unit_record = {k: int(unit[k]) for k in ("epoch_length_s", "day_start_hour", "min_worn_hours")}
    if form(settings) == "trailing":
        if plan["shards"] is not None and plan["n_shards_available"] is not None \
                and plan["n_shards_available"] < int(settings["sample_shards"]):
            warnings.warn(f"the common-mode term asks for {settings['sample_shards']} shards and the store holds "
                          f"{plan['n_shards_available']} with a pretrain_fit person: it reads every one (recorded)",
                          UserWarning, stacklevel=2)
        table = fit(root, settings=settings, read=plan, unit=unit, day=day, workers=workers, filesystem=filesystem,
                    progress=progress)
        facts: dict[str, t.Any] = {}
        counts = {k: v for k, v in _counts(table).items() if k in ("n_cells", "n_cells_with_term",
                                                                     "n_cells_below_min_people")}
    else:
        table, facts = fit_annual(root, settings=settings, plan_=plan["plan"], unit=unit, day=day, workers=workers,
                                  filesystem=filesystem, progress=progress,
                                  split_cut_points=term_identity.get("split_cut_points"))
        facts = {"form": "annual", "sets": list(settings["people"]), "participants_fingerprint":
                 participants_fingerprint, **facts}
        counts = _counts(table)
    record = {
        "id": cm_id, "settings": settings, "split": split, "split_id": split_id,
        "canonical_build_id": canonical_build_id, "unit": unit_record,
        "day": dict(day), "features": list(day_features.ALL_FEATURES),
        "people": people_statement(settings),
        "shards": plan["shards"], "n_shards_available": plan["n_shards_available"],
        "n_people": len(plan["people"]), "people_fingerprint": runs.people_fingerprint(plan["people"]),
        **counts,
        "dates": None if table.empty else [str(table["date"].min().date()), str(table["date"].max().date())],
        **facts,
    }
    table_path, record_path = term_paths(root, cm_id)
    paths.mkdir(paths.parent(table_path), filesystem)
    buffer = io.BytesIO()
    table.to_parquet(buffer, index=False)
    paths.write_bytes(table_path, buffer.getvalue(), filesystem)
    paths.write_bytes(record_path, json.dumps(_plain(record), indent=2, sort_keys=True).encode("utf-8"), filesystem)
    return table, record


def _plain(value: t.Any) -> t.Any:
    """``value`` with numpy scalars as Python numbers, for JSON."""
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value
