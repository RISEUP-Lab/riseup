"""Peri-anchor profiles of the raw day features, a diagnostic.

Before asking why a detector misses a change, ask whether there is a change to miss. This module
answers that on the features themselves, with no scorer: each scored start's day features (and each
calendar-matched **pseudo-episode**'s, a control's copy of the case's hot window moved onto days cold
for them) laid out on the days around the anchor, standardised against the person's own earlier days,
and summarised over people. Pure: frames and arrays in, aggregate frames out; nothing is read or
written here. These are library functions, with no runner in this release.
It reads no score and chooses nothing: a diagnostic.

**Words.** An **episode** is one anchored stretch of one person's record: a *start* (a scored start of
the state task, anchored on its anchor) or a *pseudo-episode* (a matched control's pseudo-window,
anchored on its **pseudo-anchor** ``window_start + hot_pre``, the day its window's hit stretch ends
before). An **offset** is a window's date less the anchor, in days: the window dated D (noon on D − 1 to
noon on D, ``windowing/stream.py``) sits at offset ``D − anchor``, so the hit stretch's last window is at
−1. A **set** is one matched set of ``splits/<split>_matching.parquet``: a case (a start) and its
controls, matched on the calendar by whoever froze the split.

The steps, each a function:

1. :func:`match_episodes` -- the episodes and the sets' members. The split's ``task_set`` is joined
   onto **every** member of every set, case and controls alike, and a set is refused (left out and
   counted, :data:`REFUSALS`) when its case or any control is outside the selection data: that the
   controls share their case's subset is a property of the draw, not of the matching file, which
   carries no subset column. A set whose case is not one of the task's starts is refused too.
2. :func:`align` -- one person's windows laid out on the offsets around each of their anchors, a window
   that is not **scored** (fewer than the task's worn hours, ``StreamDays.scored``) given no value,
   as the detector gives it none.
3. :func:`standardise` -- per episode and feature, against the episode's own **baseline** offsets
   (:data:`BASELINE`, days −365 to −120): ``z`` = (value − mean) / SD (sample SD), and ``relative`` =
   value / mean − 1 for the features on a ratio scale (:data:`RELATIVE_FEATURES`). Fewer than
   ``min_baseline_days`` baseline windows with a value: not standardised, counted
   (``too_few_baseline_days``); an SD of 0 (or, for ``relative``, a mean that is not positive): counted
   as ``no_spread``. A **circular** feature (``windowing/features/day.CIRCULAR``) is standardised on
   its wrapped difference from the baseline's circular mean (``windowing/features/day.wrap``, the
   scorer's convention), and has no ``relative`` scale. Beside them, ``raw``: the value itself, every
   episode, no baseline needed (a linear feature only), for an episode whose record holds no baseline
   and for the matched comparison, which calendar matching makes meaningful on the feature's own scale.
4. The aggregates, every one carrying the people it covers (``n_people``), so an export step can hold
   each row to a disclosure floor (none is applied here):
   :func:`profile_table` (per feature, role, scale and offset: mean, median, quartiles),
   :func:`set_differences` (the within-set case − control-mean difference with a set-resampling
   interval, per offset and over the hit stretch), :func:`hit_change` (the distribution over people of
   a person's mean change over the hit stretch: mean, deciles, shares beyond thresholds),
   :func:`baseline_counts` and :func:`summary`.

A person with several starts gives several episodes, each with its own baseline. A control drawn for
two cases at the same pseudo-anchor is one episode belonging to two sets.

:func:`pseudo_starts` hands the pseudo-episodes to the readings as a start set of their own (the readings'
``pseudo_episodes``): the chosen detector read on them at its threshold is an empirical null matched on calendar
time and record position, the same definition of a pseudo-episode as this module's.
"""

from __future__ import annotations

import dataclasses
import typing as t
import warnings

import numpy as np
import pandas as pd

from riseup.analysis import bootstrap
from riseup.preprocessing.windowing.features.day import wrap

__all__ = [
    "BASELINE",
    "BASELINE_COUNT_COLUMNS",
    "DECILES",
    "DIFFERENCE_COLUMNS",
    "EPISODE_COLUMNS",
    "HIT_CHANGE_COLUMNS",
    "MEMBER_COLUMNS",
    "MIN_BASELINE_DAYS",
    "OFFSETS",
    "PROFILE_COLUMNS",
    "REFUSALS",
    "RELATIVE_FEATURES",
    "ROLES",
    "SCALES",
    "SHARE_THRESHOLDS",
    "STATUSES",
    "SUMMARY_COLUMNS",
    "Episodes",
    "Standardised",
    "align",
    "baseline_counts",
    "hit_change",
    "hit_means",
    "match_episodes",
    "offsets_of",
    "profile_table",
    "pseudo_starts",
    "set_differences",
    "standardise",
    "summary",
]

_PID = "participant_id"

#: The offsets laid out, both ends in: a year before the anchor to half a year after.
OFFSETS: tuple[int, int] = (-365, 180)
#: The baseline each episode is standardised against, both ends in: its own days −365 to −120.
BASELINE: tuple[int, int] = (-365, -120)
#: Fewer baseline windows with a value than this: the episode is not standardised for that feature.
MIN_BASELINE_DAYS: int = 28
#: The roles of an episode: a scored start, or a matched control's pseudo-episode.
ROLES: tuple[str, ...] = ("start", "pseudo")
#: The scales a value is read on (:func:`standardise`).
SCALES: tuple[str, ...] = ("z", "relative", "raw")
#: The features read on the ``relative`` scale too: counts, durations and heart rates, on a ratio scale. A clock
#: time (``sleep_onset``, ``l5_start``, ...) has no meaningful ratio; a residual (``hr_activity_adj``) no zero.
RELATIVE_FEATURES: tuple[str, ...] = ("steps_total", "worn_hours", "hr_waking_mean", "hr_sleep_min", "TST", "WASO",
                                      "hr_sleep_rest")
#: Why an episode is or is not standardised for a feature on a scale (:func:`standardise`).
STATUSES: tuple[str, ...] = ("standardised", "too_few_baseline_days", "no_spread")
#: Why a matched set is left out (:func:`match_episodes`).
REFUSALS: tuple[str, ...] = ("case_outside_selection", "control_outside_selection", "case_not_a_start")
#: The quantiles of :func:`hit_change`'s distribution over people.
DECILES: tuple[float, ...] = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)
#: The thresholds of :func:`hit_change`'s shares, per scale: the share of people whose mean change over the hit
#: stretch is below −t and above +t, for each t (0.5 and 1 SD; for the ``relative`` ones, 10 % and 20 %).
#: A scale without thresholds (``raw``: a level, not a change) has no hit-change rows.
SHARE_THRESHOLDS: dict[str, tuple[float, ...]] = {"z": (0.5, 1.0), "relative": (0.1, 0.2)}

#: :attr:`Episodes.episodes`: one row per episode, ``episode`` its row number.
EPISODE_COLUMNS: list[str] = ["episode", _PID, "role", "anchor", "state", "task_set"]
#: :attr:`Episodes.members`: every kept set's members, the case at rank 0.
MEMBER_COLUMNS: list[str] = ["set_id", "rank", "episode"]
#: :func:`profile_table`'s rows.
PROFILE_COLUMNS: list[str] = ["feature", "role", "scale", "offset_days", "n_episodes", "n_people", "mean", "median",
                              "q25", "q75"]
#: :func:`set_differences`'s rows; ``offset_days`` null is the hit stretch's mean.
DIFFERENCE_COLUMNS: list[str] = ["feature", "scale", "offset_days", "mean", "ci_low", "ci_high", "n_sets", "n_people",
                                  "n_case_people", "n_control_people"]
#: :func:`hit_change`'s rows, one statistic each.
HIT_CHANGE_COLUMNS: list[str] = ["feature", "role", "scale", "statistic", "value", "n_episodes", "n_people"]
#: :func:`baseline_counts`'s rows.
BASELINE_COUNT_COLUMNS: list[str] = ["feature", "role", "scale", "status", "n_episodes", "n_people"]
#: :func:`summary`'s rows.
SUMMARY_COLUMNS: list[str] = ["statistic", "value", "n_people"]

_DAY = pd.Timedelta(1, "D")


@dataclasses.dataclass(frozen=True)
class Episodes:
    """The episodes a profile reads and the matched sets they form (:func:`match_episodes`).

    Attributes
    ----------
    episodes : pandas.DataFrame
        :data:`EPISODE_COLUMNS`: the starts first, in the order given, then the pseudo-episodes sorted by person
        and anchor. ``state`` is a start's ``label_state`` and a pseudo-episode's case state.
    members : pandas.DataFrame
        :data:`MEMBER_COLUMNS`, sorted by set and rank.
    refused : pandas.DataFrame
        One row per :data:`REFUSALS` reason: ``reason``, ``n_sets``, ``n_people`` (the refused sets' members).
    match_rule : pandas.Series or None
        Each kept set's ``match_rule`` (0 primary, 1-3 the fallbacks), indexed by ``set_id``, where the file has the
        column; ``None`` otherwise.
    """

    episodes: pd.DataFrame
    members: pd.DataFrame
    refused: pd.DataFrame
    match_rule: pd.Series | None = None

    @property
    def roles(self) -> np.ndarray:
        return self.episodes["role"].astype(str).to_numpy()

    @property
    def people(self) -> np.ndarray:
        return self.episodes[_PID].astype(str).to_numpy()


def offsets_of(offsets: tuple[int, int]) -> np.ndarray:
    """The offsets ``lo`` to ``hi``, both in, as ``int64``."""
    lo, hi = (int(v) for v in offsets)
    if hi < lo:
        raise ValueError(f"offsets {offsets!r} end before they start")
    return np.arange(lo, hi + 1, dtype="int64")


def match_episodes(starts: pd.DataFrame, sets: pd.DataFrame, *, labelling: str, subsets: pd.Series,
                   selection: t.Sequence[str], hot_pre: int, hot_post: int) -> Episodes:
    """The episodes and the matched sets (module docstring, step 1).

    A matched-sets file holds **one row per member per start**: the case's and each control's rows carry the
    same window, the whole hot window. A set's start is found among ``starts`` by its case and its anchor, the
    window's first day + ``hot_pre``: a window ``[s − H, s − 1]`` (``hot_pre`` *H*, ``hot_post`` 0) or
    ``[anchor − hot_pre, anchor + hot_post]``, either length accepted. The case's hot days are the start's, from the
    labels' hot units, never the window's (``analysis.novelty.layout.hot_days``).

    Parameters
    ----------
    starts : pandas.DataFrame
        The task's hot units in the selection data: ``participant_id``, ``start`` and ``end`` (the unit's span, both
        in; a start may have several rows, one per run of its hot days), ``anchor``, ``label_state``, ``task_set``. A
        reading's starts (``tasks.support.reading_starts``) may lack ``start``, ``end`` and ``label_state``: their
        span and state are then not checked.
    sets : pandas.DataFrame
        A matched-sets file's rows (``splits.MATCHED_SET_COLUMNS``, and ``match_rule`` where present), every task and
        labelling: those with ``task`` ``state`` and ``labelling`` ``labelling`` are read.
    labelling : str
        The task's labelling.
    subsets : pandas.Series
        Each ``pretrain_held_out`` person's ``task_set``, indexed by ``participant_id``: joined onto every member.
    selection : sequence of str
        The subsets read (``task_select``; ``task_fit`` and ``task_select`` where no rung fits across people,
        ``models.novelty.experiment.selection_subsets``).
    hot_pre, hot_post : int
        The labelling's hot window: a set's window is ``hot_pre`` days (``hot_post`` 0) or
        ``hot_pre + 1 + hot_post``; the anchor ``window_start + hot_pre``.

    Raises
    ------
    ValueError
        A start outside the selection data, or a hot unit outside ``[anchor − hot_pre, anchor + hot_post]``; a kept
        member's window of another length.
    """
    chosen = set(selection)
    starts = starts.reset_index(drop=True)
    start_subsets = starts["task_set"].astype("string")
    if not start_subsets.isin(list(chosen)).fillna(False).all():
        raise ValueError(f"every start must be in the selection data {sorted(chosen)}")
    if "start" in starts.columns and "end" in starts.columns:
        lo = starts["anchor"] - pd.Timedelta(int(hot_pre), "D")
        hi = starts["anchor"] + pd.Timedelta(int(hot_post), "D")
        if not ((starts["start"] >= lo) & (starts["end"] <= hi)).all():
            raise ValueError("a start's hot units lie in [anchor - hot_pre, anchor + hot_post]")
    if "label_state" not in starts.columns:
        starts = starts.assign(label_state=pd.NA)        # a reading's starts: the state is not checked
    # One start per person and anchor (a start may have one hot unit per run).
    first = ~starts.assign(_pid=starts[_PID].astype(str))[["_pid", "anchor"]].duplicated().to_numpy()
    starts = starts.loc[first].reset_index(drop=True)
    start_subsets = starts["task_set"].astype("string")
    rows = sets.loc[(sets["task"].astype(str) == "state").to_numpy() & (sets["labelling"].astype(str) == labelling)
                    .to_numpy()].copy()
    rows["_pid"] = rows[_PID].astype(str)
    by_id = subsets.copy()
    by_id.index = by_id.index.astype(str)
    rows["_subset"] = rows["_pid"].map(by_id).astype("string")
    rows["_inside"] = rows["_subset"].isin(list(chosen)).fillna(False).to_numpy(dtype=bool)
    rows["anchor"] = pd.to_datetime(rows["window_start"]) + pd.Timedelta(int(hot_pre), "D")
    is_case = (rows["role"].astype(str) == "case").to_numpy()
    case_inside = rows.loc[is_case].groupby("set_id")["_inside"].all()
    controls_inside = rows.loc[~is_case].groupby("set_id")["_inside"].all()
    set_ids = pd.Index(sorted(rows["set_id"].unique()))
    case_ok = case_inside.reindex(set_ids, fill_value=False).to_numpy(dtype=bool)
    ctrl_ok = controls_inside.reindex(set_ids, fill_value=True).to_numpy(dtype=bool)
    reason = pd.Series(pd.array([None] * len(set_ids), dtype="string"), index=set_ids)
    reason[~case_ok] = "case_outside_selection"
    reason[case_ok & ~ctrl_ok] = "control_outside_selection"
    # Each remaining case is one of the starts: the same person, anchor and state.
    key = starts.assign(_pid=starts[_PID].astype(str), _start_row=np.arange(len(starts)))
    cases = rows.loc[is_case & rows["set_id"].isin(set_ids[reason.isna().to_numpy()]).to_numpy()]
    found = cases.merge(key[["_pid", "anchor", "label_state", "_start_row"]], on=["_pid", "anchor"], how="left")
    same_state = (found["case_state"].astype(str) == found["label_state"].astype(str)) | found["label_state"].isna()
    found = found.loc[found["_start_row"].notna() & same_state]
    found = found.drop_duplicates("set_id")
    matched = pd.Index(found["set_id"].unique())
    reason[reason.isna() & ~reason.index.isin(matched)] = "case_not_a_start"
    kept_sets = set_ids[reason.isna().to_numpy()]
    kept = rows.loc[rows["set_id"].isin(kept_sets)]
    length = ((kept["window_end"] - kept["window_start"]) / _DAY).astype("int64") + 1
    lengths = {int(hot_pre), int(hot_pre) + 1 + int(hot_post)}
    if (~length.isin(sorted(lengths))).any():
        raise ValueError(f"a matched set's window is not {' or '.join(str(n) for n in sorted(lengths))} days long "
                         f"(hot_pre, or hot_pre + 1 + hot_post): the sets are not {labelling!r}'s state matching")
    # The episodes: the starts, then each distinct (control, pseudo-anchor).
    start_eps = pd.DataFrame({"episode": np.arange(len(starts), dtype="int64"),
                              _PID: starts[_PID].astype(str).to_numpy(), "role": "start",
                              "anchor": pd.to_datetime(starts["anchor"]).to_numpy(dtype="datetime64[ns]"),
                              "state": starts["label_state"].astype("string").to_numpy(),
                              "task_set": start_subsets.astype(str).to_numpy()})
    controls = kept.loc[kept["role"].astype(str) != "case"].drop_duplicates(["set_id", "rank"])
    pseudo = (controls[["_pid", "anchor", "case_state", "_subset"]].drop_duplicates(["_pid", "anchor"])
              .sort_values(["_pid", "anchor"], kind="stable").reset_index(drop=True))
    pseudo_eps = pd.DataFrame({"episode": np.arange(len(starts), len(starts) + len(pseudo), dtype="int64"),
                               _PID: pseudo["_pid"].to_numpy(), "role": "pseudo",
                               "anchor": pseudo["anchor"].to_numpy(dtype="datetime64[ns]"),
                               "state": pseudo["case_state"].astype(str).to_numpy(),
                               "task_set": pseudo["_subset"].astype(str).to_numpy()})
    episodes = pd.concat([f for f in (start_eps, pseudo_eps) if len(f)] or [start_eps], ignore_index=True)
    episodes[_PID] = episodes[_PID].astype("string")
    episodes["role"] = episodes["role"].astype("string")
    episodes["state"] = episodes["state"].astype("string")
    episodes["task_set"] = episodes["task_set"].astype("string")
    case_members = found.loc[found["set_id"].isin(kept_sets)]
    pseudo_index = pseudo.assign(episode=pseudo_eps["episode"].to_numpy())[["_pid", "anchor", "episode"]]
    control_members = controls.merge(pseudo_index, on=["_pid", "anchor"], how="left", validate="many_to_one")
    members = pd.concat([
        pd.DataFrame({"set_id": case_members["set_id"].to_numpy(dtype="int64"), "rank": 0,
                      "episode": case_members["_start_row"].to_numpy(dtype="int64")}),
        pd.DataFrame({"set_id": control_members["set_id"].to_numpy(dtype="int64"),
                      "rank": control_members["rank"].to_numpy(dtype="int64"),
                      "episode": control_members["episode"].to_numpy(dtype="int64")}),
    ], ignore_index=True).sort_values(["set_id", "rank"], kind="stable").reset_index(drop=True)
    members = members.astype({"set_id": "int64", "rank": "int64", "episode": "int64"})
    refused = []
    for why in REFUSALS:
        ids = reason.index[(reason == why).fillna(False).to_numpy(dtype=bool)]
        refused.append({"reason": why, "n_sets": int(len(ids)),
                        "n_people": int(rows.loc[rows["set_id"].isin(ids), "_pid"].nunique())})
    rule = None
    if "match_rule" in kept.columns:
        rule = kept.drop_duplicates("set_id").set_index("set_id")["match_rule"].astype("int64")
    return Episodes(episodes=episodes, members=members, refused=pd.DataFrame(refused), match_rule=rule)


def pseudo_starts(episodes: Episodes, *, hot_pre: int, hot_post: int, representative: pd.Series) -> pd.DataFrame:
    """The pseudo-episodes of :func:`match_episodes` as a start set of their own (the readings' ``pseudo_episodes``,
    ``analysis.novelty.readings.read``'s ``pseudo``): one row per distinct control and pseudo-anchor, in the columns
    a state task's starts are read in (``layout.starts_frame``): ``participant_id``, ``start_key`` (the
    pseudo-anchor's date, ``YYYY-MM-DD``), ``anchor`` (the pseudo-anchor), ``hot_pre``, ``hot_post``, ``task_set``
    (the control's) and ``representative`` (the control's, from ``representative``, indexed by ``participant_id``;
    false where it has none). Its hit stretch is then ``[pseudo-anchor − hot_pre, pseudo-anchor − 1]``, days cold for
    the control by the matching's construction, so a hit there is a pure null: what the detector does on days matched
    to the case's in calendar time and record position, on which nothing happens.

    Examples
    --------
    A control matched to a case anchored on 27 May whose pseudo-window starts on 3 April (moved by 7 days onto its
    cold days, ``hot_pre`` 56) has the pseudo-anchor 29 May and the hit stretch 3 April to 28 May.
    """
    pseudo = episodes.episodes.loc[episodes.roles == "pseudo"]
    pid = pseudo[_PID].astype(str)
    held = representative.copy()
    held.index = held.index.astype(str)
    held = held[~held.index.duplicated()]
    anchor = pd.to_datetime(pseudo["anchor"])
    out = pd.DataFrame({
        _PID: pd.array(pid.to_numpy(), dtype="string"),
        "start_key": pd.array(anchor.dt.strftime("%Y-%m-%d").to_numpy(), dtype="string"),
        "anchor": anchor.to_numpy(dtype="datetime64[ns]"),
        "hot_pre": pd.array([int(hot_pre)] * len(pseudo), dtype="Int64"),
        "hot_post": pd.array([int(hot_post)] * len(pseudo), dtype="Int64"),
        "task_set": pd.array(pseudo["task_set"].astype(str).to_numpy(), dtype="string"),
        "representative": pd.array(held.astype("boolean").reindex(pid.to_numpy()).fillna(False).to_numpy(dtype=bool),
                                   dtype="boolean"),
    })
    return out.reset_index(drop=True)


def align(dates: pd.DatetimeIndex, values: np.ndarray, scored: np.ndarray, anchors: t.Sequence[t.Any], *,
          offsets: tuple[int, int]) -> np.ndarray:
    """One person's windows on the offsets around each anchor (module docstring, step 2).

    Parameters
    ----------
    dates : pandas.DatetimeIndex
        Each window's date (``StreamDays.dates``), at midnight.
    values : numpy.ndarray
        ``(n_windows, n_features)``: the windows' features (``day_features``), NaN where none.
    scored : numpy.ndarray
        ``(n_windows,)`` bool, ``StreamDays.scored``: a window that is not scored gives no value.
    anchors : sequence of datetime
        The person's episodes' anchors, at midnight.
    offsets : (int, int)
        :data:`OFFSETS` or another range, both ends in.

    Returns
    -------
    numpy.ndarray
        ``(len(anchors), n_offsets, n_features)`` float64, NaN where there is no scored window.
    """
    values = np.asarray(values, dtype="float64")
    if values.ndim != 2 or len(values) != len(dates) or len(np.asarray(scored)) != len(dates):
        raise ValueError("values must be (n_windows, n_features) and scored (n_windows,), one row per date")
    steps = offsets_of(offsets)
    masked = np.where(np.asarray(scored, dtype=bool)[:, None], values, np.nan)
    out = np.full((len(anchors), len(steps), values.shape[1]), np.nan)
    index = pd.DatetimeIndex(dates)
    for k, anchor in enumerate(anchors):
        target = pd.Timestamp(anchor).normalize() + pd.to_timedelta(steps, unit="D")
        at = index.get_indexer(target)
        hit = at >= 0
        out[k, hit, :] = masked[at[hit], :]
    return out


@dataclasses.dataclass(frozen=True)
class Standardised:
    """The episodes' values on each scale (:func:`standardise`).

    Attributes
    ----------
    values : dict
        Scale -> ``(n_episodes, n_offsets, n_features)`` float64; NaN where there is no value or the episode is not
        standardised for the feature; the ``relative`` scale NaN for every feature outside
        :data:`RELATIVE_FEATURES` and every circular one; ``raw`` the values themselves, NaN for a circular one.
    status : dict
        Scale -> ``(n_episodes, n_features)`` object array of :data:`STATUSES`, ``None`` where the scale does not
        apply to the feature, and throughout ``raw``, which standardises nothing.
    features : tuple of str
    circular : tuple of str
        The circular features among them.
    """

    values: dict[str, np.ndarray]
    status: dict[str, np.ndarray]
    features: tuple[str, ...]
    circular: tuple[str, ...] = ()

    def scales(self, feature: str) -> list[str]:
        """The scales ``feature`` is read on: ``z`` always, ``relative`` for a ratio-scale, linear feature."""
        return [s for s in SCALES if _applies(s, feature, self.circular)]


def _applies(scale: str, feature: str, circular: t.Collection[str]) -> bool:
    if scale == "z":
        return True
    if scale == "raw":
        return feature not in circular       # a linear mean of a clock hour that wraps is no summary
    return feature in RELATIVE_FEATURES and feature not in circular


def standardise(values: np.ndarray, *, features: t.Sequence[str], offsets: tuple[int, int],
                baseline: tuple[int, int], min_baseline_days: int,
                circular: t.Mapping[str, float]) -> Standardised:
    """Each episode's values against its own baseline (module docstring, step 3).

    Parameters
    ----------
    values : numpy.ndarray
        ``(n_episodes, n_offsets, n_features)`` (:func:`align`, stacked).
    features : sequence of str
        The features' names, in the array's order.
    offsets, baseline : (int, int)
        The array's offsets and the baseline's, both ends in; the baseline inside the offsets.
    min_baseline_days : int
        Fewest baseline windows with a value for an episode to be standardised.
    circular : mapping
        Circular feature -> period (``windowing/features/day.CIRCULAR``).
    """
    values = np.asarray(values, dtype="float64")
    features = tuple(features)
    steps = offsets_of(offsets)
    if values.ndim != 3 or values.shape[1] != len(steps) or values.shape[2] != len(features):
        raise ValueError(f"values must be (n_episodes, {len(steps)} offsets, {len(features)} features)")
    lo, hi = (int(v) for v in baseline)
    in_base = (steps >= lo) & (steps <= hi)
    if not in_base.any():
        raise ValueError(f"the baseline {baseline!r} lies outside the offsets {offsets!r}")
    n_ep = values.shape[0]
    z = np.full(values.shape, np.nan)
    rel = np.full(values.shape, np.nan)
    raw = np.full(values.shape, np.nan)
    status = {"z": np.full((n_ep, len(features)), None, dtype=object),
              "relative": np.full((n_ep, len(features)), None, dtype=object),
              "raw": np.full((n_ep, len(features)), None, dtype=object)}
    for k, feature in enumerate(features):
        x = values[:, :, k]
        if _applies("raw", feature, circular):
            raw[:, :, k] = x
        if feature in circular:
            # The wrapped difference from the baseline's circular mean (NaN for an episode with no baseline value).
            period = float(circular[feature])
            angle = 2.0 * np.pi * x[:, in_base] / period
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                centre = np.arctan2(np.nanmean(np.sin(angle), axis=1), np.nanmean(np.cos(angle), axis=1))
            x = wrap(x - (centre * period / (2.0 * np.pi))[:, None], period)
        base = x[:, in_base]
        n = np.sum(~np.isnan(base), axis=1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            mean = np.nanmean(base, axis=1)
            sd = np.nanstd(base, axis=1, ddof=1)
        enough = n >= int(min_baseline_days)
        spread = enough & (sd > 0)
        status["z"][:, k] = np.where(~enough, "too_few_baseline_days", np.where(spread, "standardised", "no_spread"))
        z[spread, :, k] = (x[spread] - mean[spread, None]) / sd[spread, None]
        if _applies("relative", feature, circular):
            positive = enough & (mean > 0)
            status["relative"][:, k] = np.where(~enough, "too_few_baseline_days",
                                                np.where(positive, "standardised", "no_spread"))
            rel[positive, :, k] = x[positive] / mean[positive, None] - 1.0
    return Standardised(values={"z": z, "relative": rel, "raw": raw}, status=status, features=features,
                        circular=tuple(f for f in features if f in circular))


def _distinct(codes: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Per column of ``mask`` ``(n_rows, n_cols)``, the distinct ``codes`` among its true rows."""
    if mask.shape[0] == 0:
        return np.zeros(mask.shape[1], dtype="int64")
    order = np.argsort(codes, kind="stable")
    sorted_codes = codes[order]
    first = np.flatnonzero(np.r_[True, sorted_codes[1:] != sorted_codes[:-1]])
    return np.logical_or.reduceat(mask[order], first, axis=0).sum(axis=0).astype("int64")


def _codes(people: np.ndarray) -> np.ndarray:
    return np.unique(people, return_inverse=True)[1]


def profile_table(episodes: Episodes, data: Standardised, *, offsets: tuple[int, int]) -> pd.DataFrame:
    """Per feature, role, scale and offset: the episodes' mean, median and quartiles, and their people
    (:data:`PROFILE_COLUMNS`). An offset where no episode of the role has a value gives no row."""
    steps = offsets_of(offsets)
    roles, people = episodes.roles, episodes.people
    out = []
    for k, feature in enumerate(data.features):
        for scale in data.scales(feature):
            for role in ROLES:
                rows = roles == role
                v = data.values[scale][rows, :, k]
                present = ~np.isnan(v)
                n_ep = present.sum(axis=0)
                if not n_ep.any():
                    continue
                n_people = _distinct(_codes(people[rows]), present)
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    mean = np.nanmean(v, axis=0)
                    q25, median, q75 = np.nanpercentile(v, [25, 50, 75], axis=0)
                keep = n_ep > 0
                out.append(pd.DataFrame({"feature": feature, "role": role, "scale": scale,
                                         "offset_days": steps[keep], "n_episodes": n_ep[keep],
                                         "n_people": n_people[keep], "mean": mean[keep], "median": median[keep],
                                         "q25": q25[keep], "q75": q75[keep]}))
    return _frame(out, PROFILE_COLUMNS, {"offset_days": "int64", "n_episodes": "int64", "n_people": "int64"})


def hit_means(values: np.ndarray, *, offsets: tuple[int, int], hit_stretch: tuple[int, int]) -> np.ndarray:
    """Each episode's mean over its hit stretch's windows with a value: ``(n_episodes, n_features)``, NaN with none.

    ``hit_stretch`` is ``(−hot_pre, −1)``, both ends in.
    """
    steps = offsets_of(offsets)
    lo, hi = (int(v) for v in hit_stretch)
    inside = (steps >= lo) & (steps <= hi)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        return np.nanmean(values[:, inside, :], axis=1)


def set_differences(episodes: Episodes, data: Standardised, *, offsets: tuple[int, int],
                    hit_stretch: tuple[int, int], n_draws: int, seed: int, alpha: float) -> pd.DataFrame:
    """The within-set case − control difference, per feature, scale and offset, and over the hit stretch
    (:data:`DIFFERENCE_COLUMNS`; ``offset_days`` null: each member's :func:`hit_means`).

    At an offset, a set counts when its case has a value and at least one control has one; its difference is the
    case's value less the mean of its controls' values. ``mean`` is the mean over the sets that count; the interval
    the ``alpha`` percentile interval of ``n_draws`` draws resampling the sets (``bootstrap.cluster_weights``,
    seeded by ``seed``, one set of draws for every feature, scale and offset), NaN where fewer than two sets count,
    since no draw can then differ from them (``bootstrap.can_vary``); ``n_sets`` the sets that count;
    ``n_people`` the distinct people among their members with a value there, and ``n_case_people`` and
    ``n_control_people`` the same among the cases and among the controls: a row describes two groups, and an export
    step holds each to its floor.
    """
    members = episodes.members
    steps = offsets_of(offsets)
    if members.empty:
        return _frame([], DIFFERENCE_COLUMNS, {"offset_days": "Int64", "n_sets": "int64", "n_people": "int64", "n_case_people": "int64",
                                                    "n_control_people": "int64"})
    set_ids = np.unique(members["set_id"].to_numpy())
    s_index = np.searchsorted(set_ids, members["set_id"].to_numpy())
    episode = members["episode"].to_numpy()
    is_case = members["rank"].to_numpy() == 0
    codes = _codes(episodes.people[episode])
    rng = bootstrap.draw_seed(int(seed), "novelty-profiles", "sets")
    weights = bootstrap.cluster_weights(set_ids, int(n_draws), rng) if n_draws > 0 else np.zeros((0, len(set_ids)))
    out = []
    for k, feature in enumerate(data.features):
        for scale in data.scales(feature):
            per_offset = data.values[scale][:, :, k]
            hit = hit_means(data.values[scale][:, :, [k]], offsets=offsets, hit_stretch=hit_stretch)
            for label, grid in ((steps, per_offset), (None, hit)):
                out.append(_difference_rows(feature, scale, label, grid[episode], s_index, is_case, codes,
                                            len(set_ids), weights, alpha))
    return _frame([f for f in out if f is not None], DIFFERENCE_COLUMNS,
                  {"offset_days": "Int64", "n_sets": "int64", "n_people": "int64", "n_case_people": "int64",
                                                    "n_control_people": "int64"})


def _difference_rows(feature, scale, offsets, member_values, s_index, is_case, codes, n_sets, weights, alpha):
    """:func:`set_differences` for one feature and scale over one grid (offsets, or the hit stretch's one column)."""
    present = ~np.isnan(member_values)
    filled = np.where(present, member_values, 0.0)
    n_cols = member_values.shape[1]
    case = np.full((n_sets, n_cols), np.nan)
    case[s_index[is_case]] = member_values[is_case]
    ctrl_sum = np.zeros((n_sets, n_cols))
    ctrl_n = np.zeros((n_sets, n_cols))
    np.add.at(ctrl_sum, s_index[~is_case], filled[~is_case])
    np.add.at(ctrl_n, s_index[~is_case], present[~is_case].astype("float64"))
    with np.errstate(invalid="ignore", divide="ignore"):
        diff = case - ctrl_sum / ctrl_n
    counts = ~np.isnan(diff)
    n = counts.sum(axis=0)
    if not n.any():
        return None
    d0 = np.where(counts, diff, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = d0.sum(axis=0) / n
        draws = (weights @ d0) / (weights @ counts.astype("float64")) if len(weights) else np.zeros((0, n_cols))
    intervals = np.array([bootstrap.percentile_interval(draws[:, j], alpha)
                          if n[j] and bootstrap.can_vary(np.flatnonzero(counts[:, j])) else (np.nan, np.nan)
                          for j in range(n_cols)]).reshape(n_cols, 2)
    contributing = present & counts[s_index]
    people = _distinct(codes, contributing)
    case_people = _distinct(codes[is_case], contributing[is_case])
    control_people = _distinct(codes[~is_case], contributing[~is_case])
    keep = n > 0
    offset_days = (pd.array(np.asarray(offsets)[keep], dtype="Int64") if offsets is not None
                   else pd.array([pd.NA] * int(keep.sum()), dtype="Int64"))
    return pd.DataFrame({"feature": feature, "scale": scale, "offset_days": offset_days, "mean": mean[keep],
                         "ci_low": intervals[keep, 0], "ci_high": intervals[keep, 1], "n_sets": n[keep],
                         "n_people": people[keep], "n_case_people": case_people[keep],
                         "n_control_people": control_people[keep]})


def hit_change(episodes: Episodes, data: Standardised, *, offsets: tuple[int, int], hit_stretch: tuple[int, int],
               deciles: t.Sequence[float], thresholds: t.Mapping[str, t.Sequence[float]]) -> pd.DataFrame:
    """The distribution over people of the mean change over the hit stretch (:data:`HIT_CHANGE_COLUMNS`).

    A person's value is the mean of their episodes' :func:`hit_means` (each episode equally), per role: starts and
    pseudo-episodes are read apart, the second the first's null. Statistics: ``mean``; ``p<q>`` for each decile;
    ``share_below_-<t>`` and ``share_above_<t>`` for each of the scale's thresholds (the share of people beyond).
    Only the scales ``thresholds`` names (a change: ``z``, ``relative``; ``raw`` is a level).
    """
    roles, people = episodes.roles, episodes.people
    out = []
    for k, feature in enumerate(data.features):
        for scale in (s for s in data.scales(feature) if s in thresholds):
            means = hit_means(data.values[scale][:, :, [k]], offsets=offsets, hit_stretch=hit_stretch)[:, 0]
            for role in ROLES:
                rows = (roles == role) & ~np.isnan(means)
                if not rows.any():
                    continue
                person = pd.Series(means[rows]).groupby(people[rows]).mean().to_numpy()
                n_people, n_ep = len(person), int(rows.sum())
                stats = [("mean", float(person.mean()))]
                stats += [(f"p{round(q * 100):d}", float(np.quantile(person, q))) for q in deciles]
                for limit in thresholds[scale]:
                    stats.append((f"share_below_-{limit:g}", float(np.mean(person < -limit))))
                    stats.append((f"share_above_{limit:g}", float(np.mean(person > limit))))
                out.append(pd.DataFrame({"feature": feature, "role": role, "scale": scale,
                                         "statistic": [s for s, _ in stats], "value": [v for _, v in stats],
                                         "n_episodes": n_ep, "n_people": n_people}))
    return _frame(out, HIT_CHANGE_COLUMNS, {"n_episodes": "int64", "n_people": "int64"})


def baseline_counts(episodes: Episodes, data: Standardised) -> pd.DataFrame:
    """Per feature, role and scale, how many episodes (and people) were standardised and why the others were not
    (:data:`BASELINE_COUNT_COLUMNS`; a status with no episode gives no row)."""
    roles, people = episodes.roles, episodes.people
    out = []
    for k, feature in enumerate(data.features):
        for scale in data.scales(feature):
            column = data.status[scale][:, k]
            for role in ROLES:
                for status in STATUSES:
                    rows = (roles == role) & (column == status)
                    if rows.any():
                        out.append({"feature": feature, "role": role, "scale": scale, "status": status,
                                    "n_episodes": int(rows.sum()), "n_people": int(len(set(people[rows])))})
    return _frame([pd.DataFrame(out)] if out else [], BASELINE_COUNT_COLUMNS,
                  {"n_episodes": "int64", "n_people": "int64"})


def summary(episodes: Episodes) -> pd.DataFrame:
    """The episodes and sets read, and the sets refused by reason (:data:`SUMMARY_COLUMNS`): ``starts``,
    ``starts_in_a_set``, ``sets``, ``sets_with_a_control``, ``pseudo_episodes``, ``refused_<reason>``; each with the
    distinct people it covers."""
    ep, members = episodes.episodes, episodes.members
    people = episodes.people
    starts = episodes.roles == "start"
    pseudo = episodes.roles == "pseudo"
    in_set = np.zeros(len(ep), dtype=bool)
    in_set[members.loc[members["rank"] == 0, "episode"].to_numpy(dtype="int64")] = True
    with_control = members.loc[members["rank"] > 0, "set_id"].unique()
    set_people = members.assign(_p=people[members["episode"].to_numpy(dtype="int64")])
    rows = [("starts", int(starts.sum()), len(set(people[starts]))),
            ("starts_in_a_set", int(in_set.sum()), len(set(people[in_set]))),
            ("sets", int(members["set_id"].nunique()), int(set_people["_p"].nunique())),
            ("sets_with_a_control", int(len(with_control)),
             int(set_people.loc[set_people["set_id"].isin(with_control), "_p"].nunique())),
            ("pseudo_episodes", int(pseudo.sum()), len(set(people[pseudo])))]
    rows += [(f"refused_{r['reason']}", int(r["n_sets"]), int(r["n_people"])) for _, r in episodes.refused.iterrows()]
    return pd.DataFrame(rows, columns=SUMMARY_COLUMNS).astype({"value": "int64", "n_people": "int64"})


def _frame(parts: list[pd.DataFrame], columns: list[str], dtypes: t.Mapping[str, str]) -> pd.DataFrame:
    parts = [p for p in parts if p is not None and len(p)]
    if not parts:
        frame = pd.DataFrame({c: pd.Series(dtype="float64") for c in columns})
    else:
        frame = pd.concat(parts, ignore_index=True)[columns]
    for column in columns:
        if column in dtypes:
            frame[column] = frame[column].astype(dtypes[column])
        elif column in ("feature", "role", "scale", "status", "statistic"):
            frame[column] = frame[column].astype("string")
        else:
            frame[column] = frame[column].astype("float64")
    return frame.reset_index(drop=True)
