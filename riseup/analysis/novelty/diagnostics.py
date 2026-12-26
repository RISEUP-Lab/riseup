"""The diagnostics of a novelty experiment: every stream round, and every output it stores, read beside the readings.

The readings (:mod:`.readings`) read each rung's chosen detector. The **diagnostics** read every round: how far each
output moves on the hit stretches with no choice involved, its profile around the anchor, how much of it the
calendar date explains, every round's own detector, and the choice made again on part of the selection data. Like
the readings they **never choose**: nothing here is read back by a choice, and they read only the subsets the record
reads (a sealed ``task_evaluate`` is in none of them).

Seven tables, rows of :data:`TABLE_COLUMNS` (the record appends ``rung``):

- ``contrasts`` (:func:`contrasts`): for each output, the mean over the start holders' hit-stretch days less the
  mean over the same people's cold days, and that difference in cold-day SDs, with a people-resampling interval;
- ``aligned_outputs`` (:func:`aligned_outputs`): each output's mean over the starts on every day from
  −:data:`ALIGNED_OUTPUT_DAYS` to +:data:`ALIGNED_OUTPUT_DAYS` of the anchor, against the people's cold days;
- ``calendar`` (:func:`calendar`): the share of each output's variance on cold days that the calendar date
  explains across people, the size of a common-mode term before it is built;
- ``rounds`` (:func:`read_alarms`): every round's own chosen configuration (its ``metrics.json`` entry) read on
  each subset, the chance floors and the time-shift surrogate's p beside each, the position-matched floor
  (``readings``' ``chance_position_matched``) and the lift over floor (b)
  (:func:`lift`);
- ``replication`` (:func:`pick`): the choice made on ``task_fit`` alone and read on ``task_select``, with the same
  two;
- ``null_max`` (:func:`null_max_rows`): the grid's best selection-data sensitivity against its distribution
  under the time-shift surrogate;
- ``alarm_profile`` (:func:`alarm_profile`): each round's chosen configuration's alarm rate per scored window on
  the starts by 14-day bin of offset from the anchor, a year before it to half a year after, beside the controls' cold
  windows' rate and the position-matched chance per bin: is the detector weak, or is the hot window misplaced?

**The position-matched floor here** is ``readings.read``'s, by the same helpers (``readings._band_sums``,
``readings._band_rates``, ``readings._position_counts``): :func:`alarms_on`, given the host's bands of days since the
latest burn-in ended (:func:`position_bands`), keeps each person's scored, non-frozen cold windows and their alarms per
band and each start's stretch windows per band, so each part's rates are its own people's, as a subset read on its own
layout gives them. A table written before these columns existed reads back with them NaN
(``analysis.io.results.read_novelty_table``, :data:`ADDED_COLUMNS`).

**Words.** A *part* (:class:`Part`) is one subset read, on a *host* layout that holds its people: the selection data
host ``task_select`` too, so one layout serves both. An *output* is a stored score: ``daily.m<M>``, ``z.m<M>`` (the
``scores`` table, laid out in the layout's grids), ``feature.<f>`` (a feature's *q*) and ``domain.<d>`` (a domain's
directional re-ranked score; both from ``feature_scores``). *Hit-stretch days* are the days of a start's hit stretch
(``metrics.episodes.hit_stretches``, the layout's ``lo`` to ``hi``), each counted once for a person with two starts.

**One pass** (:class:`OutputSums`). A round's outputs are read once: the scores from the host's grids, the feature
and domain scores as blocks of whole people (``models.io.runs.iter_round_scores``), each block reduced at once to
per-person sums on hot and cold days, per-start values at each offset from the anchor and per-date sums. Every
subset is then summed from the same sums, since a part's people are some of its host's. Memory holds one block.

**The time-shift surrogate** (:func:`shifted_sensitivity`, floor (b)): each start holder's alarms on their scored,
non-frozen windows moved along those windows by ``1 + ⌊u (n − 1)⌋`` places (circularly; ``n`` the windows, no shift
where ``n ≤ 1``), ``u`` one uniform fraction per person and draw (:func:`shift_fractions`, seeded by the
experiment's bootstrap seed and the subset), the same for every configuration and round: the draws of different
configurations are made of the same shifts, so their correlation is kept, as the null maximum needs. Only the
alarms move, a few a person, never the series. Where two configurations score different windows (*M* = 2 scores
fewer days than *M* = 1) the same fraction lands on different windows, so their draws are correlated, not equal.
Reading the observed alarms the same way, a hit is an alarm (any) in the hit stretch; the surrogate moves the alarms
on scored, non-frozen windows (as :func:`.readings.read`'s).

**The intervals** come from people-resampling draws over a part's people (:func:`part_weights`). An interval whose
own people (the start holders, for a contrast or a reading on the starts) hold no stratum of two or more has NaN
bounds, since no draw can differ from them (:func:`part_varies`, ``analysis.bootstrap.can_vary``).

Pure: the layouts come from :mod:`.layout`, the feature rows from the caller.
"""

from __future__ import annotations

import dataclasses
import gc
import math
import typing as t

import numpy as np
import pandas as pd

from riseup.analysis import bootstrap, permutation
from riseup.analysis.metrics import episodes
from riseup.analysis.novelty import alarms, readings
from riseup.analysis.novelty.calibrate import Calibration, Configuration, unmarked
from riseup.analysis.novelty.layout import Layout
from riseup.models import schema as models_schema

__all__ = [
    "ADDED_COLUMNS",
    "CHANCE_RANDOM_FORM",
    "CHANCE_RANDOM_TABLES",
    "check_chance_random_form",
    "check_within_person_form",
    "WITHIN_PERSON_FORM",
    "WITHIN_PERSON_TABLES",
    "EARLIER_CHANCE_RANDOM_FORMS",
    "ALARM_PROFILE_BIN_DAYS",
    "ALARM_PROFILE_DRAWS",
    "ALARM_PROFILE_OFFSETS",
    "ALIGNED_OUTPUT_DAYS",
    "ALIGNED_OUTPUT_DRAWS",
    "DIRECTIONAL",
    "STATEMENTS",
    "TABLE_COLUMNS",
    "TWO_SIDED",
    "AlarmProfileCounts",
    "Alarms",
    "OutputSums",
    "Part",
    "alarm_profile",
    "aligned_outputs",
    "alarms_on",
    "calendar",
    "contrasts",
    "frame",
    "hosts",
    "lift",
    "null_max_rows",
    "part_of",
    "part_varies",
    "part_weights",
    "pick",
    "position_bands",
    "profile_bins",
    "RoundConfiguration",
    "read_alarms",
    "read_round",
    "record_entry",
    "replication_candidate",
    "replication_row",
    "shift_fractions",
    "shifted_sensitivity",
]

#: The days either side of the anchor :func:`aligned_outputs` spans (a year, so a drift from month −12 shows).
ALIGNED_OUTPUT_DAYS: int = 365
#: The people-resampling draws of :func:`aligned_outputs`' intervals: fixed and recorded (15 or more outputs ×
#: 731 days × every round, so fewer than the readings' draws).
ALIGNED_OUTPUT_DRAWS: int = 200
#: The direction word of a feature read two-sided (none in the experiment's ``direction``), and of a domain's or a
#: daily output's score, which is already directional.
TWO_SIDED: str = "two_sided"
DIRECTIONAL: str = "directional"
#: The alarm profile: the offsets from the anchor its bins span, both in (a year before it to half a year after, 39
#: bins, so day 0 opens bin 26 and the last bin ends at +181), and a bin's width in days.
ALARM_PROFILE_OFFSETS: tuple[int, int] = (-364, 181)
ALARM_PROFILE_BIN_DAYS: int = 14
#: The people-resampling stream of the alarm profile's intervals (``part_weights``' ``what``), at the experiment's
#: draws and seed.
ALARM_PROFILE_DRAWS: str = "novelty-diagnostics-alarm-profile"

_NAN = float("nan")

#: Each table's columns before ``rung`` (``analysis.io.results.novelty_columns`` appends it).
TABLE_COLUMNS: dict[str, list[str]] = {
    "contrasts": ["task_set", "round", "output", "direction", "hot_mean", "cold_mean", "cold_sd", "difference",
                  "difference_sd", "ci_low", "ci_high", "n_starts", "n_people", "n_hot_days", "n_cold_days"],
    "aligned_outputs": ["task_set", "round", "output", "offset_days", "mean", "ci_low", "ci_high", "n"],
    "calendar": ["task_set", "round", "output", "eta_squared", "epsilon_squared", "n_dates", "n_days", "n_people"],
    "rounds": ["task_set", "round", "setting", "configuration", "threshold", "sensitivity", "false_alarm_rate",
               "chance_analytic", "chance_rate_matched", "chance_time_shift", "chance_time_shift_p", "n_starts",
               "chance_position_matched", "lift"],
    "replication": ["scope", "chosen_round", "configuration", "threshold", "task_fit_score", "task_fit_sensitivity",
                    "task_select_sensitivity", "task_select_ci_low", "task_select_ci_high",
                    "task_select_false_alarm_rate", "task_select_chance_analytic", "task_select_chance_time_shift",
                    "task_select_chance_time_shift_p", "n_starts_task_fit", "n_starts_task_select",
                    "task_select_chance_position_matched", "task_select_lift"],
    "null_max": ["scope", "observed_max", "null_mean", "null_q95", "p_value", "n_draws", "n_configurations"],
    "alarm_profile": ["task_set", "round", "configuration", "offset_start", "offset_end", "alarm_rate", "ci_low",
                      "ci_high", "cold_rate", "chance_position_matched", "frozen_share", "n_starts", "n_windows"],
}
#: The columns a table gained after records were first written, appended
#: before ``rung``: a table written before holds every other column in order, and reads back with these NaN
#: (``analysis.io.results.read_novelty_table``), until a ``--rescore`` rewrites it.
ADDED_COLUMNS: dict[str, tuple[str, ...]] = {
    "rounds": ("chance_position_matched", "lift"),
    "replication": ("task_select_chance_position_matched", "task_select_lift"),
}
#: The form of the random-alarm check a record's ``chance_random`` holds: with the detectors' quiet period
#: *q*, ``λ d / 365.25`` for *d* hot days up to *q* and the renewal share beyond, no number at a rate of ``365.25 / q``
#: or more (``metrics.episodes.chance_random``). The record says so (:func:`record_entry`); a record that says another
#: form, or none, holds a figure today's code would not write under that name, and is refused where it is read
#: (:func:`check_chance_random_form`, :data:`EARLIER_CHANCE_RANDOM_FORMS`).
CHANCE_RANDOM_FORM: str = "renewal"
#: What each earlier form held under ``chance_random`` (the key a record says, ``None`` for a record that says none),
#: as the refusal of such a record names it.
EARLIER_CHANCE_RANDOM_FORMS: dict[str | None, str] = {
    None: "1 - exp(-rate * hot days / 365.25), the form without a quiet period",
    "quiet_period": ("min(1, rate * hot days / 365.25), a figure even at a rate of 365.25 / q or more where today's "
                     "check has none, and no number where a hot window is longer than the quiet period"),
}
#: The novelty tables whose rows hold the random-alarm check (``analysis.io.results.read_novelty_table`` reads each
#: only from a record of today's form; a novelty record's leaderboard (b) holds it too, and
#: ``analysis.io.results.read_experiment`` reads that only from such a record).
CHANCE_RANDOM_TABLES: tuple[str, ...] = ("measures", "curve")
#: The form of the within-person reference a record's ``within_person_ratio`` holds: hot and cold days compared within
#: a person and a band of days learned (``analysis.novelty.within_person``). A record that does not say so holds, under
#: that name and in the ``above_1`` and ``warns`` read off it, the ratio over a person's days whatever the detector had
#: learned by then, and is refused where they are read (:func:`check_within_person_form`).
WITHIN_PERSON_FORM: str = "days_learned"
#: The novelty tables whose rows hold it (as :data:`CHANCE_RANDOM_TABLES`).
WITHIN_PERSON_TABLES: tuple[str, ...] = ("measures",)
_STRINGS: dict[str, tuple[str, ...]] = {
    "contrasts": ("task_set", "round", "output", "direction"),
    "aligned_outputs": ("task_set", "round", "output"),
    "calendar": ("task_set", "round", "output"),
    "rounds": ("task_set", "round", "setting", "configuration"),
    "replication": ("scope", "chosen_round", "configuration"),
    "null_max": ("scope",),
    "alarm_profile": ("task_set", "round", "configuration"),
}
_INTS: dict[str, tuple[str, ...]] = {
    "contrasts": ("n_starts", "n_people", "n_hot_days", "n_cold_days"),
    "aligned_outputs": ("offset_days", "n"),
    "calendar": ("n_dates", "n_days", "n_people"),
    "rounds": ("n_starts",),
    "replication": ("n_starts_task_fit", "n_starts_task_select"),
    "null_max": ("n_draws", "n_configurations"),
    "alarm_profile": ("offset_start", "offset_end", "n_starts", "n_windows"),
}

#: What the record says of each table (``record.novelty.diagnostics``, :func:`record_entry`).
STATEMENTS: dict[str, str] = {
    "contrasts": (
        "Per round, subset and output: the mean over the start holders' hit-stretch days with a value less the "
        "mean over the same people's cold days with one (difference), and that over the cold days' SD (pooled, ddof "
        "0; difference_sd), its percentile interval from the experiment's people-resampling draws; no choice is "
        "involved. daily.* and z.* on every round; feature.* and domain.* on the rounds sharing the rung's chosen "
        "round's gate (one a window). direction: the feature's (low, high, two_sided); directional for a domain's or "
        "a daily score"),
    "aligned_outputs": (
        "The same outputs' mean over the subset's starts on every day from -365 to +365 of the anchor (a day no "
        "start has a value on has no row), and the subset's people's cold days (offset_days null), with intervals "
        "from 200 people-resampling draws"),
    "calendar": (
        "The share of each output's variance on the subset's cold days that the calendar date explains across "
        "people (eta_squared, between-date over total sum of squares) and its bias-adjusted form (epsilon_squared, "
        "which is about 0 where the date explains nothing): the size of a common-mode term before it is built"),
    "rounds": (
        "Every round's own chosen configuration (its metrics.json entry, calibrated on the selection data) read "
        "at its threshold on each subset: sensitivity, the controls' false-alarm rate, floor (a) at the subset's alarm "
        "rate (chance_analytic) and at the start holders' own cold-window rate (chance_rate_matched; NaN where floor "
        "(a) does not apply, a stretch longer than R), and the time-shift surrogate's mean and p (shared shift "
        "fractions, see null_max); chance_position_matched: floor (a) with each stretch window's own rate, "
        "the alarm rate on the subset's scored, non-frozen cold windows in the same band of days since the latest "
        "burn-in ended (readings.POSITION_BANDS; a person with no burn-in window counted from their first processed "
        "window), as the readings' chance_position_matched at lead 0, NaN where floor (a) does not apply; lift: "
        "the sensitivity over chance_time_shift (floor (b)), NaN where that floor is 0 or NaN; a round with "
        "no reachable configuration has a row with no configuration and NaN. A table written before "
        "chance_position_matched and lift reads them NaN until a --rescore"),
    "replication": (
        "The choice made on task_fit alone (every configuration of every round calibrated on the controls' "
        "cold days of task_fit and chosen by the study's rule on its starts, ties drawn with the experiment's seed; "
        "task_fit_score the selection metric less its tie-break term) and read on "
        "task_select at its task_fit threshold, beside task_select's floors, its position-matched floor and its "
        "lift over floor (b) (as rounds'); scope rung; detector (the best of a detector's competing rungs' picks, "
        "rung the detector's name: record.novelty.detector_choices); and overall (the best of every competing "
        "rung's picks); only where the selection data are task_fit and task_select"),
    "null_max": (
        "The grid's best selection-data sensitivity (every reachable configuration of every round at its "
        "selection-data threshold) against its distribution under the time-shift surrogate: each start holder's "
        "alarms moved by 1 + floor(u (n - 1)) of their scored, non-frozen windows, u one fraction per person and "
        "draw shared by every configuration, round and rung, so the configurations' correlation is kept; where two "
        "configurations score different windows (M = 2 scores fewer days) the same fraction lands on different "
        "windows; the maximum over the configurations per draw; p (k + 1) / (B + 1); scope rung, detector (over a "
        "detector's competing rungs, rung the detector's name) and overall (over every competing rung)"),
    "alarm_profile": (
        "Per round, at its own chosen configuration (as rounds') and subset: on the subset's starts, by 14-day "
        "bin of offset from the anchor (offset_start to offset_end, both in, -364 to +181), the alarms over the "
        "windows with a score (frozen ones included: frozen_share of them were scored on a frozen state), pooled "
        "over the starts (alarm_rate), with a percentile interval from the experiment's people-resampling draws; "
        "cold_rate, the same rate over the controls' scored, non-frozen cold windows; chance_position_matched, the mean "
        "over the bin's windows of the rate of their band of days since the latest burn-in ended (rounds' rates); "
        "n_starts the starts with a window in the bin; no rows for a round with no reachable configuration. It "
        "asks whether the detector is weak or the hot window misplaced"),
}


def record_entry() -> dict[str, t.Any]:
    """The record's ``novelty.diagnostics`` entry: one statement a table (:data:`STATEMENTS`) and the constants, the
    random-alarm check's form (:data:`CHANCE_RANDOM_FORM`) and the within-person reference's
    (:data:`WITHIN_PERSON_FORM`) among them."""
    return {"tables": dict(STATEMENTS), "chance_random_form": CHANCE_RANDOM_FORM,
            "within_person_form": WITHIN_PERSON_FORM,
            "aligned_output_days": ALIGNED_OUTPUT_DAYS,
            "aligned_output_draws": ALIGNED_OUTPUT_DRAWS, "surrogate_draws": readings.SURROGATE_DRAWS,
            "position_bands": list(readings.POSITION_BANDS), "alarm_profile_offsets": list(ALARM_PROFILE_OFFSETS),
            "alarm_profile_bin_days": ALARM_PROFILE_BIN_DAYS,
            "says": "diagnostics never choose: nothing in them is read back by a choice"}


def check_chance_random_form(record: t.Mapping[str, t.Any], table: str) -> None:
    """Refuse reading the random-alarm check from a novelty record whose ``novelty.diagnostics`` does not say it holds
    today's form (:data:`CHANCE_RANDOM_FORM`): a record of an earlier form (:data:`EARLIER_CHANCE_RANDOM_FORMS`) holds
    under the name ``chance_random`` a figure today's code would not write, and must not pass as current. ``table`` is
    the table read, as the refusal names it (a novelty table's file, ``novelty_<name>``, or the record's leaderboard
    (b)).

    Raises
    ------
    ValueError
        The record says another form, or none; ``--rescore`` rewrites it from its rounds.
    """
    held = (((record.get("novelty") or {}).get("diagnostics") or {}).get("chance_random_form"))
    if held != CHANCE_RANDOM_FORM:
        said = "records no chance_random_form" if held is None else f"records chance_random_form {held!r}"
        was = EARLIER_CHANCE_RANDOM_FORMS.get(held, "a form this code does not know")
        raise ValueError(f"{table}: the record {said}: its chance_random is {was}, not today's form "
                         f"({CHANCE_RANDOM_FORM!r}: the renewal share beyond the quiet period); run the "
                         "experiment again with --rescore to rewrite it")


def check_within_person_form(record: t.Mapping[str, t.Any], table: str) -> None:
    """Refuse reading the within-person reference from a novelty record whose ``novelty.diagnostics`` does not say it
    holds today's form (:data:`WITHIN_PERSON_FORM`), as :func:`check_chance_random_form` refuses the random-alarm
    check's; ``table`` is the table read, as the refusal names it.

    Raises
    ------
    ValueError
        The record says another form, or none; ``--rescore`` rewrites it from its rounds.
    """
    held = (((record.get("novelty") or {}).get("diagnostics") or {}).get("within_person_form"))
    if held != WITHIN_PERSON_FORM:
        said = "records no within_person_form" if held is None else f"records within_person_form {held!r}"
        was = ("the ratio over all of a person's hot and cold days" if held is None
               else "a form this code does not know")
        raise ValueError(f"{table}: the record {said}: its within_person_ratio is {was}, not today's form "
                         f"({WITHIN_PERSON_FORM!r}: days compared at the same length of learning); run the experiment "
                         "again with --rescore to rewrite it")


def frame(name: str, rows: t.Sequence[t.Mapping[str, t.Any]]) -> pd.DataFrame:
    """Rows of table ``name`` as a frame of :data:`TABLE_COLUMNS`: text as ``string``, counts as ``Int64``, the rest
    ``float64``."""
    columns = TABLE_COLUMNS[name]
    out = pd.DataFrame(list(rows), columns=columns)
    for c in columns:
        if c in _STRINGS[name]:
            out[c] = out[c].astype("string")
        elif c in _INTS[name]:
            out[c] = out[c].astype("Int64")
        else:
            out[c] = out[c].astype("float64")
    return out


# --- parts and hosts --------------------------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Part:
    """One subset read, on a host layout holding its people (module docstring).

    Attributes
    ----------
    label : str
        The subset's name, as the record writes it (``task_fit+task_select``).
    people : numpy.ndarray
        The host's rows of the part's people, ascending.
    starts : numpy.ndarray
        The indices of the part's starts among the host's ``starts`` rows, ascending.
    """

    label: str
    people: np.ndarray
    starts: np.ndarray


def hosts(subsets_in: t.Sequence[tuple[str, t.Sequence[str]]]) -> list[tuple[str, tuple[str, ...]]]:
    """The subsets read that no other one holds: one layout each, serving itself and the subsets inside it."""
    out = []
    for label, subsets in subsets_in:
        if not any(set(subsets) < set(other) for _, other in subsets_in):
            out.append((label, tuple(subsets)))
    return out


def part_of(layout: Layout, label: str, subsets: t.Sequence[str]) -> Part:
    """The part of ``layout`` that subset ``label`` (its task sets ``subsets``) holds."""
    wanted = list(subsets)
    people = np.flatnonzero(pd.Series(layout.subset, dtype=object).isin(wanted).to_numpy(dtype=bool))
    starts = np.flatnonzero(layout.starts["task_set"].astype("string").isin(wanted).fillna(False)
                            .to_numpy(dtype=bool))
    return Part(label=label, people=people, starts=starts)


def _holders(layout: Layout, part: Part) -> np.ndarray:
    """The host rows of the part's start holders, ascending."""
    return np.unique(layout.starts["row"].to_numpy(dtype="int64")[part.starts])


def part_weights(layout: Layout, part: Part, n_draws: int, *, seed: int, what: str) -> np.ndarray:
    """``(B, n_part_people)`` people-resampling weights over the part's people, strata: holds a start in the part
    (the readings' strata)."""
    n = len(part.people)
    if n_draws <= 0 or n == 0:
        return np.zeros((0, n))
    holds = np.zeros(n, dtype="int64")
    holds[np.searchsorted(part.people, _holders(layout, part))] = 1
    people = np.asarray(layout.people.astype(str))[part.people]
    return bootstrap.stratified_cluster_weights(people, holds, int(n_draws), bootstrap.draw_seed(seed, what, part.label))


def part_varies(layout: Layout, part: Part, rows: np.ndarray) -> bool:
    """Whether a draw of :func:`part_weights` can differ on the people at the layout's ``rows`` (repeats allowed):
    ``bootstrap.can_vary`` over them and their strata (holds a start in the part). A layout holds one row per
    person, so a row stands for its person, with no id read."""
    rows = np.asarray(rows, dtype="int64")
    holds = np.isin(rows, _holders(layout, part)).astype("int64")
    return bootstrap.can_vary(rows, holds)


# --- one pass over a round's outputs ----------------------------------------------------------------------------


class OutputSums:
    """A round's outputs on one host layout, reduced as they are read (module docstring, "one pass").

    Per output: each person's sum, count and (cold days) sum of squares on their hit-stretch days and their cold days
    with a value; each start's value on every day from −``days`` to +``days`` of its anchor; and, per task set and
    calendar date, the count, sum and sum of squares over cold days. Sums are accumulated person by person in the
    rows' order (``numpy.bincount``), so a person's sums do not depend on who else the host holds.

    Parameters
    ----------
    layout : Layout
        The host: its people, cold days and starts.
    outputs : sequence of str
        The outputs reduced, in the order the tables list them.
    days : int
        The offsets :func:`aligned_outputs` spans.
    """

    def __init__(self, layout: Layout, outputs: t.Sequence[str], *, days: int = ALIGNED_OUTPUT_DAYS) -> None:
        self.layout = layout
        self.outputs = list(outputs)
        self.days = int(days)
        self._index = {name: i for i, name in enumerate(self.outputs)}
        n_people, n_days = layout.series.restart.shape
        starts = layout.starts
        self.start_rows = starts["row"].to_numpy(dtype="int64")
        self.anchor = starts["anchor_col"].to_numpy(dtype="int64")
        lo, hi = starts["lo"].to_numpy(dtype="int64"), starts["hi"].to_numpy(dtype="int64")
        self.hot = np.zeros((n_people, n_days), dtype=bool)
        for row, a, b in zip(self.start_rows, lo, hi):
            if b >= a:
                self.hot[row, max(a, 0):max(min(b + 1, n_days), 0)] = True
        n_out, n_starts, width = len(self.outputs), len(starts), 2 * self.days + 1
        self.hot_sum = np.zeros((n_out, n_people))
        self.hot_n = np.zeros((n_out, n_people), dtype="int64")
        self.cold_sum = np.zeros((n_out, n_people))
        self.cold_sq = np.zeros((n_out, n_people))
        self.cold_n = np.zeros((n_out, n_people), dtype="int64")
        self.at = np.zeros((n_out, n_starts, width), dtype="float32")
        self.at_n = np.zeros((n_out, n_starts, width), dtype=bool)
        self.seen = np.zeros(n_out, dtype=bool)
        # The k-th start of each person, k = 0 .. (most starts a person holds) − 1; −1 where they hold fewer.
        counts = np.bincount(self.start_rows, minlength=n_people)
        order = np.argsort(self.start_rows, kind="stable")
        first = np.cumsum(counts) - counts
        self._kth = [np.where(counts > k, order[np.minimum(first + k, max(len(order) - 1, 0))], -1)
                     for k in range(int(counts.max(initial=0)))]
        # Per (task set, date): the calendar.
        self.subset_names = sorted({str(s) for s in layout.subset if s is not None})
        code = {name: i for i, name in enumerate(self.subset_names)}
        self.subset_code = np.array([code.get(str(s), -1) if s is not None else -1 for s in layout.subset],
                                    dtype="int64")
        first_day = layout.series.first_day
        self.day0 = int(first_day.min()) if n_people else 0
        self.n_dates = int((first_day.max() - self.day0 + n_days)) if n_people else 0
        shape = (n_out, max(len(self.subset_names), 1), max(self.n_dates, 1))
        self.date_n = np.zeros(shape, dtype="int64")
        self.date_sum = np.zeros(shape)
        self.date_sq = np.zeros(shape)

    def _add(self, o: int, rows: np.ndarray, cols: np.ndarray, values: np.ndarray) -> None:
        n_people = self.hot.shape[0]
        self.seen[o] = True
        hot = self.hot[rows, cols]
        self.hot_sum[o] += np.bincount(rows[hot], weights=values[hot], minlength=n_people)
        self.hot_n[o] += np.bincount(rows[hot], minlength=n_people)
        cold = self.layout.cold[rows, cols]
        r, v = rows[cold], values[cold]
        self.cold_sum[o] += np.bincount(r, weights=v, minlength=n_people)
        self.cold_sq[o] += np.bincount(r, weights=v * v, minlength=n_people)
        self.cold_n[o] += np.bincount(r, minlength=n_people)
        subset = self.subset_code[r]
        ok = subset >= 0
        date = self.layout.series.first_day[r] + cols[cold] - self.day0
        flat = subset[ok] * self.date_n.shape[2] + date[ok]
        size = self.date_n.shape[1] * self.date_n.shape[2]
        self.date_n[o] += np.bincount(flat, minlength=size).reshape(self.date_n.shape[1:])
        self.date_sum[o] += np.bincount(flat, weights=v[ok], minlength=size).reshape(self.date_n.shape[1:])
        self.date_sq[o] += np.bincount(flat, weights=v[ok] * v[ok], minlength=size).reshape(self.date_n.shape[1:])
        width = 2 * self.days + 1
        for kth in self._kth:
            j = kth[rows]
            ok = j >= 0
            off = cols[ok] - self.anchor[j[ok]] + self.days
            inside = (off >= 0) & (off < width)
            jj, oo = j[ok][inside], off[inside]
            self.at[o, jj, oo] = values[ok][inside]
            self.at_n[o, jj, oo] = True

    def add_grid(self, name: str, grid: np.ndarray) -> None:
        """An output laid out on the host's grid (``(P, T)``, NaN where it has no value): a daily score."""
        rows, cols = np.nonzero(~np.isnan(grid))
        self._add(self._index[name], rows, cols, grid[rows, cols])

    def add_rows(self, rows_frame: pd.DataFrame) -> None:
        """A block of a round's ``feature_scores`` rows (``participant_id``, ``date``, ``output``, ``value``), holding
        whole people: rows of people outside the host, of other outputs, off the grid or on a dormant day are
        skipped, as the daily scores of dormant days are (``alarms.day_series``)."""
        layout = self.layout
        n_people, n_days = layout.series.restart.shape
        outputs = rows_frame["output"]
        names = outputs.cat.categories if hasattr(outputs, "cat") else pd.Index(sorted(set(outputs.astype(str))))
        codes = outputs.cat.codes.to_numpy() if hasattr(outputs, "cat") else names.get_indexer(outputs.astype(str))
        wanted = np.array([self._index.get(str(n), -1) for n in names], dtype="int64")
        which = np.where(codes >= 0, wanted[np.maximum(codes, 0)], -1)
        pid = rows_frame["participant_id"]
        if hasattr(pid, "cat"):
            row_of = layout.people.get_indexer(pid.cat.categories.astype(str))
            person = np.where(pid.cat.codes.to_numpy() >= 0, row_of[np.maximum(pid.cat.codes.to_numpy(), 0)], -1)
        else:
            person = layout.people.get_indexer(pid.astype(str))
        day = pd.DatetimeIndex(rows_frame["date"]).values.astype("datetime64[D]").astype("int64")
        cols = np.where(person >= 0, day - layout.series.first_day[np.maximum(person, 0)], -1)
        keep = (which >= 0) & (person >= 0) & (cols >= 0) & (cols < n_days)
        if layout.series.dormant is not None:
            keep[keep] &= ~layout.series.dormant[person[keep], cols[keep]]
        value = rows_frame["value"].to_numpy(dtype="float64")
        for o in np.unique(which[keep]):
            here = keep & (which == o)
            self._add(int(o), person[here], cols[here], value[here])


# --- contrasts, aligned outputs, calendar: choice-free readings of the outputs ----------------------------------


def contrasts(sums: OutputSums, part: Part, *, round_id: str, directions: t.Mapping[str, str], bootstrap_n: int,
              seed: int, alpha: float) -> list[dict[str, t.Any]]:
    """``contrasts``: one row a reduced output of ``sums`` on ``part``; an output never read has no row.

    Parameters
    ----------
    directions : mapping
        An output's ``direction`` word; :data:`DIRECTIONAL` for one it does not name.
    bootstrap_n, seed, alpha : int, int, float
        The experiment's people-resampling draws, their seed and the intervals' level.
    """
    layout = sums.layout
    holders = _holders(layout, part)
    weights = part_weights(layout, part, bootstrap_n, seed=seed, what="novelty-diagnostics-contrasts")
    w = weights[:, np.searchsorted(part.people, holders)] if weights.shape[0] else weights
    rows = []
    for o, name in enumerate(sums.outputs):
        if not sums.seen[o]:
            continue
        hs, hn = sums.hot_sum[o, holders], sums.hot_n[o, holders].astype("float64")
        cs, cq, cn = sums.cold_sum[o, holders], sums.cold_sq[o, holders], sums.cold_n[o, holders].astype("float64")
        hot_mean, cold_mean, cold_sd, difference, difference_sd = _contrast(hs.sum(), hn.sum(), cs.sum(), cq.sum(),
                                                                            cn.sum())
        low = high = _NAN
        if w.shape[0] and part_varies(layout, part, holders[(hn > 0) | (cn > 0)]):
            draws = _contrast(w @ hs, w @ hn, w @ cs, w @ cq, w @ cn)[4]
            low, high = bootstrap.percentile_interval(draws, alpha)
        rows.append({"task_set": part.label, "round": round_id, "output": name,
                     "direction": directions.get(name, DIRECTIONAL), "hot_mean": hot_mean, "cold_mean": cold_mean,
                     "cold_sd": cold_sd, "difference": difference, "difference_sd": difference_sd, "ci_low": low,
                     "ci_high": high, "n_starts": len(part.starts), "n_people": len(holders),
                     "n_hot_days": int(hn.sum()), "n_cold_days": int(cn.sum())})
    return rows


def _contrast(hs, hn, cs, cq, cn):
    """``(hot mean, cold mean, cold SD, difference, difference in SDs)`` from pooled sums (scalars or one per draw);
    NaN where a mean has no day, or the SD is 0."""
    hs, hn, cs, cq, cn = (np.asarray(x, dtype="float64") for x in (hs, hn, cs, cq, cn))
    with np.errstate(divide="ignore", invalid="ignore"):
        hot = np.where(hn > 0, hs / np.where(hn > 0, hn, 1.0), np.nan)
        cold = np.where(cn > 0, cs / np.where(cn > 0, cn, 1.0), np.nan)
        sd = np.sqrt(np.maximum(np.where(cn > 0, cq / np.where(cn > 0, cn, 1.0), np.nan) - cold * cold, 0.0))
        difference = hot - cold
        in_sd = np.where(sd > 0, difference / np.where(sd > 0, sd, 1.0), np.nan)
    if hot.ndim == 0:
        return float(hot), float(cold), float(sd), float(difference), float(in_sd)
    return hot, cold, sd, difference, in_sd


def aligned_outputs(sums: OutputSums, part: Part, *, round_id: str, seed: int, alpha: float,
                    n_draws: int = ALIGNED_OUTPUT_DRAWS) -> list[dict[str, t.Any]]:
    """``aligned_outputs``: per reduced output, its mean over the part's starts at every offset with a value
    (``n`` the starts with one there), and over the part's people's cold days (``offset_days`` ``None``; ``n`` the
    people with one), each with a percentile interval over ``n_draws`` people-resampling draws, every offset of an
    output from one matrix product."""
    layout = sums.layout
    weights = part_weights(layout, part, n_draws, seed=seed, what="novelty-diagnostics-aligned")
    s = part.starts
    ws = weights[:, np.searchsorted(part.people, sums.start_rows[s])] if weights.shape[0] else weights
    offsets = np.arange(-sums.days, sums.days + 1)
    rows = []
    for o, name in enumerate(sums.outputs):
        if not sums.seen[o]:
            continue
        values = sums.at[o, s].astype("float64")
        present = sums.at_n[o, s].astype("float64")
        total = present.sum(axis=0)
        mean = np.where(total > 0, values.sum(axis=0) / np.where(total > 0, total, 1.0), np.nan)
        if ws.shape[0]:
            den = ws @ present
            draws = np.where(den > 0, (ws @ values) / np.where(den > 0, den, 1.0), np.nan)
        for k in np.flatnonzero(total > 0):
            low, high = (bootstrap.percentile_interval(draws[:, k], alpha)
                         if ws.shape[0] and part_varies(layout, part, sums.start_rows[s][present[:, k] > 0])
                         else (_NAN, _NAN))
            rows.append({"task_set": part.label, "round": round_id, "output": name,
                         "offset_days": int(offsets[k]), "mean": float(mean[k]), "ci_low": low, "ci_high": high,
                         "n": int(total[k])})
        cs, cn = sums.cold_sum[o, part.people], sums.cold_n[o, part.people].astype("float64")
        cold = float(cs.sum() / cn.sum()) if cn.sum() > 0 else _NAN
        low = high = _NAN
        if weights.shape[0] and cn.sum() > 0 and part_varies(layout, part, part.people[cn > 0]):
            den = weights @ cn
            low, high = bootstrap.percentile_interval(np.where(den > 0, (weights @ cs) / np.where(den > 0, den, 1.0),
                                                               np.nan), alpha)
        rows.append({"task_set": part.label, "round": round_id, "output": name, "offset_days": None,
                     "mean": cold, "ci_low": low, "ci_high": high, "n": int((cn > 0).sum())})
    return rows


def calendar(sums: OutputSums, part: Part, subsets: t.Sequence[str], *, round_id: str) -> list[dict[str, t.Any]]:
    """``calendar``: per reduced output, the share of its variance over the part's people's cold days that
    the calendar date explains, ``eta_squared`` = SS between dates / SS total, and ``epsilon_squared`` = (SS between
    − (D − 1) · MS within) / SS total, D the dates with a value: about 0 where the date explains nothing, which
    ``eta_squared`` is not when few people share a date. NaN with fewer than two dates or no variance."""
    codes = [sums.subset_names.index(s) for s in subsets if s in sums.subset_names]
    rows = []
    for o, name in enumerate(sums.outputs):
        if not sums.seen[o]:
            continue
        n = sums.date_n[o, codes].sum(axis=0).astype("float64") if codes else np.zeros(1)
        s = sums.date_sum[o, codes].sum(axis=0) if codes else np.zeros(1)
        q = sums.date_sq[o, codes].sum(axis=0) if codes else np.zeros(1)
        dates = n > 0
        total_n, n_dates = float(n.sum()), int(dates.sum())
        eta = eps = _NAN
        if n_dates >= 2 and total_n > n_dates:
            grand = s.sum() / total_n
            ss_total = float(q.sum() - total_n * grand * grand)
            ss_between = float((s[dates] ** 2 / n[dates]).sum() - total_n * grand * grand)
            if ss_total > 0:
                ms_within = (ss_total - ss_between) / (total_n - n_dates)
                eta = ss_between / ss_total
                eps = (ss_between - (n_dates - 1) * ms_within) / ss_total
        rows.append({"task_set": part.label, "round": round_id, "output": name, "eta_squared": eta,
                     "epsilon_squared": eps, "n_dates": n_dates, "n_days": int(total_n),
                     "n_people": int((sums.cold_n[o, part.people] > 0).sum())})
    return rows


# --- rounds, replication: a configuration's alarms, read on a part ----------------------------------------------


@dataclasses.dataclass(frozen=True)
class Alarms:
    """One configuration's alarms at one threshold on a host layout (:func:`alarms_on`), kept per person and per
    start, so the layout's grids need not be.

    Attributes
    ----------
    n_scored, n_alarm_scored : numpy.ndarray
        ``(P,)``: each person's scored, non-frozen windows, and the alarms on them.
    cold_alarms : numpy.ndarray
        ``(P,)``: the alarms on the person's cold days (false alarms).
    cold_scored, cold_scored_alarms : numpy.ndarray
        ``(P,)``: the scored, non-frozen cold windows, and the alarms on them.
    holders : numpy.ndarray
        The host rows of the start holders, ascending.
    holder_n : numpy.ndarray
        Each holder's scored, non-frozen windows.
    alarm_offset, alarm_count, alarm_index : numpy.ndarray
        The holders' alarms on scored, non-frozen windows: holder *h*'s are ``alarm_index[alarm_offset[h] :
        alarm_offset[h] + alarm_count[h]]``, each its place among the holder's scored windows.
    start_holder : numpy.ndarray
        ``(S,)``: each start's holder, an index into ``holders``.
    hit : numpy.ndarray
        ``(S,)`` bool: an alarm in the start's hit stretch (lead 0).
    chances, stretch_days : numpy.ndarray
        ``(S,)``: the scored, non-frozen windows in the stretch (floor (a)'s *L*), and its calendar days.
    window_lo, window_hi : numpy.ndarray
        ``(S,)``: the stretch as places among its holder's scored windows, ``[lo, hi)``.
    position_windows, position_alarms : numpy.ndarray or None
        ``(P, len(readings.POSITION_BANDS))``: each person's scored, non-frozen cold windows per band of days since the
        latest burn-in ended, and the alarms on them (``readings._band_sums``); ``None`` without the bands.
    position_counts : numpy.ndarray or None
        ``(S, len(readings.POSITION_BANDS) + 1)``: each start's scored, non-frozen stretch windows per band, the last
        column those in no band (``readings._position_counts``); ``None`` without the bands.
    profile : AlarmProfileCounts or None
        The alarm profile's counts per start and bin, where asked (:func:`alarms_on`'s ``profile``).
    """

    n_scored: np.ndarray
    n_alarm_scored: np.ndarray
    cold_alarms: np.ndarray
    cold_scored: np.ndarray
    cold_scored_alarms: np.ndarray
    holders: np.ndarray
    holder_n: np.ndarray
    alarm_offset: np.ndarray
    alarm_count: np.ndarray
    alarm_index: np.ndarray
    start_holder: np.ndarray
    hit: np.ndarray
    chances: np.ndarray
    stretch_days: np.ndarray
    window_lo: np.ndarray
    window_hi: np.ndarray
    position_windows: np.ndarray | None = None
    position_alarms: np.ndarray | None = None
    position_counts: np.ndarray | None = None
    profile: AlarmProfileCounts | None = None


@dataclasses.dataclass(frozen=True)
class AlarmProfileCounts:
    """The alarm profile's counts on a host layout (:func:`alarm_profile`): per start and bin of
    :func:`profile_bins`, the windows with a score (``windows``, frozen ones included), the alarms on them, the frozen
    ones among them, ``(S, K)`` each, and the same windows per band of days since the latest burn-in ended
    (``by_band``, ``(S, K, len(readings.POSITION_BANDS) + 1)``, the last band none)."""

    windows: np.ndarray
    alarms: np.ndarray
    frozen: np.ndarray
    by_band: np.ndarray


def profile_bins() -> list[tuple[int, int]]:
    """The alarm profile's bins: ``(offset_start, offset_end)`` from the anchor, both in,
    :data:`ALARM_PROFILE_BIN_DAYS` wide over :data:`ALARM_PROFILE_OFFSETS`."""
    first, last = ALARM_PROFILE_OFFSETS
    return [(a, a + ALARM_PROFILE_BIN_DAYS - 1) for a in range(first, last + 1, ALARM_PROFILE_BIN_DAYS)]


def position_bands(layout: Layout) -> np.ndarray:
    """``(P, T)`` int8: each window's band of ``readings.POSITION_BANDS`` by its days since the person's latest burn-in
    ended (``readings._since_burn_in``, a person with no burn-in window counted from their first processed window),
    computed once a host and passed to :func:`alarms_on`."""
    return readings._position_band(readings._since_burn_in(layout))


def lift(sensitivity: float, floor: float) -> float:
    """The lift: the sensitivity over floor (b) (``chance_time_shift``), NaN where the floor is 0 or not a number, or
    the sensitivity is not a number. Reported, never chosen on."""
    if not (math.isfinite(floor) and floor > 0 and math.isfinite(sensitivity)):
        return _NAN
    return float(sensitivity) / float(floor)


def alarms_on(layout: Layout, configuration: Configuration, threshold: float, *, quiet_period: int,
              band: np.ndarray | None = None, profile: bool = False) -> Alarms:
    """A configuration's alarms at ``threshold`` on ``layout`` (``analysis.novelty.alarms.alarm_days``), and the
    scored, non-frozen windows its statistic has (``readings``' definition), summarised (:class:`Alarms`).

    Parameters
    ----------
    band : numpy.ndarray, optional
        The layout's bands of days since the latest burn-in ended (:func:`position_bands`): given, the position-matched
        floor's counts are kept (``read_alarms``' ``chance_position_matched``); not given, it reads NaN.
    profile : bool
        Keep the alarm profile's counts (:class:`AlarmProfileCounts`); needs ``band``.
    """
    policy, m = configuration.policy, int(configuration.m)
    det = readings.Detector(configuration=configuration, threshold=float(threshold), quiet_period=int(quiet_period),
                            budget=_NAN, grid=np.array([float(threshold)]), secondary={})
    alarm = alarms.alarm_days(layout.series, policy, m, float(threshold), quiet_period=int(quiet_period))
    scored = readings._scored(layout, det)
    on_scored = alarm & scored
    cold = layout.cold
    starts = layout.starts
    s_rows = starts["row"].to_numpy(dtype="int64")
    lo, hi = starts["lo"].to_numpy(dtype="int64"), starts["hi"].to_numpy(dtype="int64")
    holders, start_holder = np.unique(s_rows, return_inverse=True)
    n_days = alarm.shape[1]
    prefix_scored = np.zeros((len(holders), n_days + 1), dtype="int64")
    np.cumsum(scored[holders], axis=1, out=prefix_scored[:, 1:])
    prefix_alarm = np.zeros((len(holders), n_days + 1), dtype="int64")
    np.cumsum(alarm[holders], axis=1, out=prefix_alarm[:, 1:])
    a = np.clip(lo, 0, n_days)
    b = np.clip(hi + 1, 0, n_days)
    inside = b > a
    b = np.maximum(a, b)
    window_lo = prefix_scored[start_holder, a]
    window_hi = np.where(inside, prefix_scored[start_holder, b], window_lo)
    hit = np.where(inside, prefix_alarm[start_holder, b] - prefix_alarm[start_holder, a], 0) > 0
    cells_row, cells_col = np.nonzero(on_scored[holders])
    alarm_index = prefix_scored[cells_row, cells_col]
    alarm_count = np.bincount(cells_row, minlength=len(holders)).astype("int64")
    cold_scored_alarms, cold_scored = readings._cold_alarms(alarm, scored, cold)   # the rate-matched floor's
    position_windows = position_alarms = position_counts = counts = None
    if band is not None:
        position_windows, position_alarms = readings._band_sums(alarm, scored, cold, band)
        [position_counts] = readings._position_counts(s_rows, [(lo, hi)], scored, band)
        if profile:
            counts = _profile_counts(layout, alarm, band, policy.statistic(m))
    return Alarms(n_scored=scored.sum(axis=1), n_alarm_scored=on_scored.sum(axis=1),
                  cold_alarms=episodes.alarm_runs(alarm, cold).counted, cold_scored=cold_scored,
                  cold_scored_alarms=cold_scored_alarms, holders=holders,
                  holder_n=prefix_scored[:, -1].copy(), alarm_offset=np.cumsum(alarm_count) - alarm_count,
                  alarm_count=alarm_count, alarm_index=alarm_index, start_holder=start_holder, hit=hit,
                  chances=window_hi - window_lo, stretch_days=np.maximum(hi - lo + 1, 0), window_lo=window_lo,
                  window_hi=window_hi, position_windows=position_windows, position_alarms=position_alarms,
                  position_counts=position_counts, profile=counts)


def _profile_counts(layout: Layout, alarm: np.ndarray, band: np.ndarray, statistic: str) -> AlarmProfileCounts:
    """:class:`AlarmProfileCounts` on ``layout``: per start and bin (:func:`profile_bins`), its holder's windows with a
    score on ``statistic`` (frozen ones included), the alarms and the frozen windows among them, and those windows per
    band (``readings._position_counts``)."""
    present = ~np.isnan(layout.series.values[statistic])
    starts = layout.starts
    s_rows = starts["row"].to_numpy(dtype="int64")
    anchor = starts["anchor_col"].to_numpy(dtype="int64")
    windows = [(anchor + a, anchor + b) for a, b in profile_bins()]
    holders, local = np.unique(s_rows, return_inverse=True)
    out = {}
    for name, mask in (("windows", present), ("alarms", present & alarm),
                       ("frozen", present & readings._flag(layout, "frozen"))):
        prefix = readings._prefix(mask[holders])
        out[name] = np.zeros((len(s_rows), len(windows)), dtype="int64")
        for k, (a, b) in enumerate(windows):
            out[name][:, k] = readings._count(prefix, local, a, b)
        del prefix
    by_band = np.stack(readings._position_counts(s_rows, windows, present, band), axis=1)
    return AlarmProfileCounts(windows=out["windows"], alarms=out["alarms"], frozen=out["frozen"], by_band=by_band)


def shift_fractions(layout: Layout, part: Part, *, seed: int) -> np.ndarray:
    """``(SURROGATE_DRAWS, n_part_people)``: one uniform fraction per draw and person of the part, seeded by the
    experiment's bootstrap ``seed`` and the part's subset alone, so every configuration, round and rung read on the
    same subset shifts each person by the same fractions (module docstring)."""
    rng = bootstrap.draw_seed(seed, "novelty-diagnostics-time-shift", part.label)
    return rng.random((readings.SURROGATE_DRAWS, len(part.people)))


def shifted_sensitivity(al: Alarms, part: Part, fractions: np.ndarray) -> np.ndarray:
    """``(SURROGATE_DRAWS,)``: the part's sensitivity under each draw of the time-shift surrogate (module docstring),
    computed from the holders' alarms alone; NaN with no start."""
    starts = part.starts
    n_draws = fractions.shape[0]
    if len(starts) == 0:
        return np.full(n_draws, _NAN)
    holder = al.start_holder[starts]
    u = fractions[:, np.searchsorted(part.people, al.holders[holder])]          # (B, S)
    n = al.holder_n[holder]
    shift = np.where(n > 1, 1 + np.floor(u * np.maximum(n - 1, 0)).astype("int64"), 0)
    counts = al.alarm_count[holder]
    total = int(counts.sum())
    if total == 0:
        return np.zeros(n_draws)
    pair = np.repeat(np.arange(len(starts)), counts)
    within = np.arange(total) - np.repeat(np.cumsum(counts) - counts, counts)
    index = al.alarm_index[al.alarm_offset[holder][pair] + within]
    moved = (index[None, :] + shift[:, pair]) % n[pair][None, :]
    inside = (moved >= al.window_lo[starts][pair][None, :]) & (moved < al.window_hi[starts][pair][None, :])
    first = np.cumsum(counts) - counts
    hits = np.logical_or.reduceat(inside, first[counts > 0], axis=1)
    return hits.sum(axis=1) / float(len(starts))


def _floor(chances: np.ndarray, stretch_days: np.ndarray, rate: float, quiet_period: int) -> float:
    """Floor (a) at ``rate``, as the readings read it (``readings._floor``: NaN where it does not apply, a stretch
    longer than *R*, or there is no rate); NaN with no start. The tables carry no note: the record's statement says
    what a NaN floor means."""
    if len(chances) == 0:
        return _NAN
    return readings._floor(chances, stretch_days, rate, quiet_period)[0]


def read_alarms(layout: Layout, al: Alarms, part: Part, *, quiet_period: int, fractions: np.ndarray,
                weights: np.ndarray | None = None, alpha: float = 0.05) -> dict[str, t.Any]:
    """A configuration's readings on one part, the rows' figures of ``rounds`` and ``replication``.

    ``sensitivity`` (lead 0) with a percentile interval where ``weights`` (people-resampling, over the part's people)
    are given and a draw can differ on the start holders (:func:`part_varies`); the controls' ``false_alarm_rate``; ``chance_analytic`` (floor (a) at the part's alarm rate over its
    scored, non-frozen windows, as ``readings.read``) and ``chance_rate_matched`` (at the rate over the start
    holders' scored, non-frozen cold windows, pooled); ``chance_time_shift`` and its p (:func:`shifted_sensitivity`;
    ``draws`` the draws themselves); ``n_starts``; ``chance_position_matched`` (``readings.read``'s at lead
    0, the part's own band rates, :func:`_part_band_rates`; NaN where ``al`` was built without the bands, or floor (a)
    does not apply) and ``lift`` (:func:`lift`).
    """
    starts, people = part.starts, part.people
    n_starts = len(starts)
    hit = al.hit[starts].astype("float64")
    sensitivity = float(hit.mean()) if n_starts else _NAN
    low = high = _NAN
    if (weights is not None and weights.shape[0] and n_starts
            and part_varies(layout, part, al.holders[al.start_holder[starts]])):
        w = weights[:, np.searchsorted(people, al.holders[al.start_holder[starts]])]
        den = w.sum(axis=1)
        low, high = bootstrap.percentile_interval(np.where(den > 0, (w @ hit) / np.where(den > 0, den, 1.0), np.nan),
                                                  alpha)
    keep = layout.controls[people] & (layout.cold_days[people] > 0)
    try:
        rate = episodes.false_alarm_rate(layout.cold_days[people], al.cold_alarms[people],
                                         sample_weight=keep.astype("float64"))
    except ValueError:
        rate = _NAN
    scored = float(al.n_scored[people].sum())
    p = float(al.n_alarm_scored[people].sum()) / scored if scored > 0 else _NAN
    holders = al.holders[np.unique(al.start_holder[starts])]
    cold_scored = float(al.cold_scored[holders].sum())
    p_holders = float(al.cold_scored_alarms[holders].sum()) / cold_scored if cold_scored > 0 else _NAN
    chances, days = al.chances[starts], al.stretch_days[starts]
    draws = shifted_sensitivity(al, part, fractions)
    surrogate = float(np.mean(draws)) if n_starts else _NAN
    p_value = (permutation.permutation_p_value(sensitivity, draws)["p_value"]
               if n_starts and math.isfinite(sensitivity) else _NAN)
    position = _NAN
    if al.position_counts is not None and n_starts:
        # Each stretch window's own rate summed (its expected alarms), so floor (a)'s form at a rate of 1 (readings').
        expected = al.position_counts[starts] @ _part_band_rates(al, people)
        position = _floor(expected, days, 1.0 if np.isfinite(expected).all() else _NAN, quiet_period)
    return {"sensitivity": sensitivity, "ci_low": low, "ci_high": high, "false_alarm_rate": float(rate),
            "chance_analytic": _floor(chances, days, p, quiet_period),
            "chance_rate_matched": _floor(chances, days, p_holders, quiet_period),
            "chance_time_shift": surrogate, "chance_time_shift_p": float(p_value), "n_starts": n_starts,
            "chance_position_matched": float(position), "lift": lift(sensitivity, surrogate), "draws": draws}


def _part_band_rates(al: Alarms, people: np.ndarray) -> np.ndarray:
    """The position-matched floor's rates over the part's people (``readings._band_rates`` over their scored,
    non-frozen cold windows), as ``readings.read`` reads them over a subset laid out on its own."""
    return readings._band_rates(al.position_windows[people].sum(axis=0), al.position_alarms[people].sum(axis=0),
                                int(al.cold_scored[people].sum()), int(al.cold_scored_alarms[people].sum()))


def alarm_profile(layout: Layout, al: Alarms, part: Part, *, round_id: str, configuration: str, bootstrap_n: int,
                  seed: int, alpha: float) -> list[dict[str, t.Any]]:
    """The ``alarm_profile`` rows of one round's chosen configuration on one part (module docstring; one a bin of
    :func:`profile_bins`).

    Per bin, over the part's starts: ``alarm_rate`` the alarms over the windows with a score (frozen ones included),
    pooled, with a percentile interval from ``bootstrap_n`` people-resampling draws (:func:`part_weights`, stream
    :data:`ALARM_PROFILE_DRAWS`: each holder's alarms and windows summed over their starts); ``frozen_share`` the
    frozen windows among them; ``chance_position_matched`` the mean over them of their band's rate
    (:func:`_part_band_rates`, the ``rounds`` row's rates); ``cold_rate`` the alarms over the part's controls's
    scored, non-frozen cold windows; ``n_starts`` the starts with a window in the bin; ``n_windows`` the windows.
    NaN where the bin holds no window.

    Raises
    ------
    ValueError
        ``al`` built without the profile's counts (:func:`alarms_on`'s ``profile``).
    """
    counts = al.profile
    if counts is None:
        raise ValueError("an alarm profile needs alarms_on(..., band=..., profile=True)")
    starts, people = part.starts, part.people
    bins = profile_bins()
    windows, alarms_, frozen = counts.windows[starts], counts.alarms[starts], counts.frozen[starts]
    n = windows.sum(axis=0).astype("float64")
    a = alarms_.sum(axis=0).astype("float64")
    rates = _part_band_rates(al, people)
    expected = counts.by_band[starts].sum(axis=0) @ rates
    core = layout.controls[people] & (layout.cold_days[people] > 0)
    cold_windows = float(al.cold_scored[people][core].sum())
    cold_rate = float(al.cold_scored_alarms[people][core].sum()) / cold_windows if cold_windows > 0 else _NAN
    low = high = np.full(len(bins), _NAN)
    weights = part_weights(layout, part, bootstrap_n, seed=seed, what=ALARM_PROFILE_DRAWS)
    if weights.shape[0] and len(starts):
        holder_rows = al.holders[al.start_holder[starts]]
        holders, inverse = np.unique(holder_rows, return_inverse=True)
        per_a = np.zeros((len(holders), len(bins)))
        per_n = np.zeros((len(holders), len(bins)))
        np.add.at(per_a, inverse, alarms_)
        np.add.at(per_n, inverse, windows)
        w = weights[:, np.searchsorted(people, holders)]
        den = w @ per_n
        drawn = np.where(den > 0, (w @ per_a) / np.where(den > 0, den, 1.0), np.nan)
        bounds = [bootstrap.percentile_interval(drawn[:, k], alpha)
                  if n[k] > 0 and part_varies(layout, part, holders[per_n[:, k] > 0]) else (_NAN, _NAN)
                  for k in range(len(bins))]
        low, high = np.array([b[0] for b in bounds]), np.array([b[1] for b in bounds])
    rows = []
    with np.errstate(divide="ignore", invalid="ignore"):
        rate = np.where(n > 0, a / np.where(n > 0, n, 1.0), np.nan)
        chance = np.where(n > 0, expected / np.where(n > 0, n, 1.0), np.nan)
        share = np.where(n > 0, frozen.sum(axis=0) / np.where(n > 0, n, 1.0), np.nan)
    for k, (lo, hi) in enumerate(bins):
        rows.append({"task_set": part.label, "round": round_id, "configuration": configuration,
                     "offset_start": int(lo), "offset_end": int(hi), "alarm_rate": float(rate[k]),
                     "ci_low": float(low[k]), "ci_high": float(high[k]), "cold_rate": cold_rate,
                     "chance_position_matched": float(chance[k]), "frozen_share": float(share[k]),
                     "n_starts": int((windows[:, k] > 0).sum()), "n_windows": int(n[k])})
    return rows


# --- the replication and the null maximum -----------------------------------------------------------------------


def pick(candidates: t.Sequence[t.Mapping[str, t.Any]], *, seed: int, what: str) -> t.Mapping[str, t.Any] | None:
    """The candidate with the best ``task_fit_score``, a tie (``models.schema.scores_tie``) drawn with ``seed`` (as
    ``calibrate.select`` draws its own); ``None`` with no candidate scored."""
    scored = [c for c in candidates if c.get("task_fit_score") is not None and math.isfinite(c["task_fit_score"])]
    if not scored:
        return None
    best = max(c["task_fit_score"] for c in scored)
    tied = [c for c in scored if models_schema.scores_tie(c["task_fit_score"], best)]
    if len(tied) == 1:
        return tied[0]
    rng = bootstrap.draw_seed(seed, what, tuple(str(c["key"]) for c in tied))
    return tied[int(rng.integers(len(tied)))]


def replication_row(scope: str, chosen: t.Mapping[str, t.Any] | None) -> dict[str, t.Any]:
    """A ``replication`` row from a :func:`pick` (its readings on ``task_select`` under ``task_select``), or the row
    of no pick: no round and NaN. ``task_fit_score`` is shown without what the choice takes off a configuration whose
    within-person reference is not above 1 (``calibrate.unmarked``)."""
    if chosen is None:
        return {"scope": scope, "chosen_round": None, "configuration": None, "threshold": _NAN,
                "task_fit_score": _NAN, "task_fit_sensitivity": _NAN, "task_select_sensitivity": _NAN,
                "task_select_ci_low": _NAN, "task_select_ci_high": _NAN, "task_select_false_alarm_rate": _NAN,
                "task_select_chance_analytic": _NAN, "task_select_chance_time_shift": _NAN,
                "task_select_chance_time_shift_p": _NAN, "n_starts_task_fit": None, "n_starts_task_select": None,
                "task_select_chance_position_matched": _NAN, "task_select_lift": _NAN}
    ts = chosen["task_select"]
    return {"scope": scope, "chosen_round": chosen["round"], "configuration": chosen["configuration"],
            "threshold": float(chosen["threshold"]), "task_fit_score": unmarked(chosen["task_fit_score"])[0],
            "task_fit_sensitivity": float(chosen["task_fit_sensitivity"]),
            "task_select_sensitivity": ts["sensitivity"], "task_select_ci_low": ts["ci_low"],
            "task_select_ci_high": ts["ci_high"], "task_select_false_alarm_rate": ts["false_alarm_rate"],
            "task_select_chance_analytic": ts["chance_analytic"],
            "task_select_chance_time_shift": ts["chance_time_shift"],
            "task_select_chance_time_shift_p": ts["chance_time_shift_p"],
            "n_starts_task_fit": int(chosen["n_starts_task_fit"]), "n_starts_task_select": int(ts["n_starts"]),
            "task_select_chance_position_matched": ts.get("chance_position_matched", _NAN),
            "task_select_lift": ts.get("lift", _NAN)}


def replication_candidate(round_id: str, calibration: Calibration, task_select: t.Mapping[str, t.Any]
                          ) -> dict[str, t.Any]:
    """A round's ``task_fit`` choice (its ``calibrate.select(...).chosen``) and its readings on ``task_select``
    (:func:`read_alarms`, the draws dropped), as :func:`pick` and :func:`replication_row` read it."""
    label = calibration.configuration.label()
    return {"key": f"{round_id}|{label}", "round": round_id, "configuration": label,
            "threshold": float(calibration.threshold), "task_fit_score": float(calibration.score),
            "task_fit_sensitivity": float(calibration.hit_rate), "n_starts_task_fit": int(calibration.n_starts),
            "task_select": {k: v for k, v in task_select.items() if k != "draws"}}


def null_max_rows(observed: t.Mapping[str, np.ndarray], draws: t.Mapping[str, np.ndarray], *,
                  rungs: t.Sequence[str] | None = None,
                  detectors: t.Mapping[str, t.Sequence[str]] | None = None) -> list[dict[str, t.Any]]:
    """``null_max`` rows (module docstring): one a rung (``scope`` ``rung``, its name in ``rung``), one a detector of
    ``detectors`` holding a rung (``scope`` ``detector``, its name in ``rung``) and one over ``rungs`` (``scope``
    ``overall``, ``rung`` ``overall``; every rung when ``None``), in that order.

    Parameters
    ----------
    observed : mapping
        A rung -> ``(C,)``: each reachable configuration's selection-data sensitivity.
    draws : mapping
        A rung -> ``(SURROGATE_DRAWS, C)``: the same configurations' sensitivities under each draw of the surrogate,
        every rung's draws made of the same shift fractions.
    rungs : sequence of str, optional
        The rungs the overall row is over (the competing ones).
    detectors : mapping, optional
        A detector's name -> its rungs the row is over (its competing ones); a detector with none has no row.
    """
    def row(scope: str, rung: str, obs: np.ndarray, null: np.ndarray) -> dict[str, t.Any]:
        if obs.size == 0:
            return {"scope": scope, "observed_max": _NAN, "null_mean": _NAN, "null_q95": _NAN, "p_value": _NAN,
                    "n_draws": int(null.shape[0]), "n_configurations": 0, "rung": rung}
        best, maxima = float(np.max(obs)), np.max(null, axis=1)
        return {"scope": scope, "observed_max": best, "null_mean": float(np.mean(maxima)),
                "null_q95": float(np.quantile(maxima, 0.95)),
                "p_value": float(permutation.permutation_p_value(best, maxima)["p_value"]),
                "n_draws": int(null.shape[0]), "n_configurations": int(obs.size), "rung": rung}

    def over(scope: str, label: str, names: t.Sequence[str]) -> dict[str, t.Any]:
        obs = np.concatenate([np.asarray(observed[n]) for n in names])
        null = np.concatenate([np.asarray(draws[n]).reshape(-1, np.asarray(observed[n]).size) for n in names], axis=1)
        return row(scope, label, obs, null)

    out = [row("rung", name, np.asarray(observed[name]), np.asarray(draws[name])) for name in observed]
    for detector, members in (detectors or {}).items():
        names = [n for n in observed if n in members]
        if names:
            out.append(over("detector", detector, names))
    names = [n for n in observed if rungs is None or n in rungs]
    if names:
        out.append(over("overall", "overall", names))
    return out


# --- one round, end to end ------------------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class RoundConfiguration:
    """One configuration of a round's downstream grid as its ``metrics.json`` entry records it: calibrated on the
    selection data, ``threshold`` ``None`` where it did not reach the budget."""

    configuration: Configuration
    threshold: float | None

    @classmethod
    def from_record(cls, record: t.Mapping[str, t.Any]) -> RoundConfiguration:
        """A ``downstream.configurations`` entry (``calibrate.Calibration.record``)."""
        configuration = Configuration(m=int(record["top_m"]), policy=alarms.parse_policy(record["alarm_policy"]))
        reachable = bool(record.get("reachable")) and record.get("threshold") is not None
        return cls(configuration=configuration, threshold=float(record["threshold"]) if reachable else None)


def read_round(layouts: t.Mapping[str, Layout], subsets_in: t.Sequence[tuple[str, t.Sequence[str]]], *,
               round_id: str, setting: str, daily_outputs: t.Sequence[str],
               feature_frames: t.Iterable[pd.DataFrame] | None, feature_outputs: t.Sequence[str],
               directions: t.Mapping[str, str], configurations: t.Sequence[RoundConfiguration],
               chosen: RoundConfiguration | None, selection_label: str, quiet_period: int, bootstrap_n: int, seed: int,
               alpha: float) -> dict[str, t.Any]:
    """Every diagnostic of one stream round on the subsets read (module docstring) but the replication.

    Parameters
    ----------
    layouts : mapping
        Each host's label (:func:`hosts`) -> its layout, with the ``frozen`` flag (the scored, non-frozen windows).
    subsets_in : sequence of (str, sequence of str)
        The subsets read, each with its task sets (``experiments.novelty.subsets_read``).
    round_id, setting : str
        The round, and its resolved scorer setting as JSON (the ``rounds`` table's).
    daily_outputs : sequence of str
        The scores laid out in the layouts' grids, reduced on every round.
    feature_frames : iterable of pandas.DataFrame or None
        The round's ``feature_scores`` blocks (whole people, every host's people), or ``None``: the feature and
        domain outputs are not read for this round.
    feature_outputs : sequence of str
        The ``feature.<f>`` and ``domain.<d>`` outputs the blocks hold.
    directions : mapping
        Output -> its ``direction`` word (:func:`contrasts`).
    configurations : sequence of RoundConfiguration
        The round's downstream grid as calibrated on the selection data: every reachable one enters the null
        maximum.
    chosen : RoundConfiguration or None
        The round's chosen configuration (its ``metrics.json`` entry), ``None`` for a round none of whose
        configurations reached the budget: its ``rounds`` rows hold no configuration and NaN.
    selection_label : str
        The selection data's subset: the null maximum's.

    Returns
    -------
    dict
        ``rows``: table -> rows (``contrasts``, ``aligned_outputs``, ``calendar``, ``rounds``, ``alarm_profile``);
        ``observed``,
        ``draws``: the round's reachable configurations' selection-data sensitivities ``(C,)`` and their surrogate
        draws ``(SURROGATE_DRAWS, C)``.
    """
    rows: dict[str, list[dict[str, t.Any]]] = {"contrasts": [], "aligned_outputs": [], "calendar": [], "rounds": [],
                                               "alarm_profile": []}
    host_of = {label: next(h for h, held in hosts(subsets_in) if set(subsets) <= set(held))
               for label, subsets in subsets_in}
    # The contrasts, aligned outputs and calendar from one pass.
    outputs = [*daily_outputs, *(feature_outputs if feature_frames is not None else ())]
    sums = {h: OutputSums(layout, outputs) for h, layout in layouts.items()}
    for h, layout in layouts.items():
        for name in daily_outputs:
            sums[h].add_grid(name, layout.series.values[name])
    if feature_frames is not None:
        for block in feature_frames:
            for s in sums.values():
                s.add_rows(block)
            block = None
            gc.collect()  # a block a pandas reference cycle holds is let go now, not at the next full collection
    for label, subsets in subsets_in:
        s = sums[host_of[label]]
        part = part_of(s.layout, label, subsets)
        rows["contrasts"] += contrasts(s, part, round_id=round_id, directions=directions, bootstrap_n=bootstrap_n,
                                       seed=seed, alpha=alpha)
        rows["aligned_outputs"] += aligned_outputs(s, part, round_id=round_id, seed=seed, alpha=alpha)
        rows["calendar"] += calendar(s, part, subsets, round_id=round_id)
    del sums
    # The rounds and the null maximum: the configurations' alarms, one at a time.
    observed: list[float] = []
    draws: list[np.ndarray] = []
    for h, layout in layouts.items():
        mine = [(label, part_of(layout, label, subsets)) for label, subsets in subsets_in if host_of[label] == h]
        fractions = {label: shift_fractions(layout, part, seed=seed) for label, part in mine}
        grid = list(configurations) if any(label == selection_label for label, _ in mine) else []
        if chosen is not None and chosen not in grid:
            grid.append(chosen)
        band = position_bands(layout) if chosen is not None and chosen.threshold is not None else None
        for candidate in grid:
            if candidate.threshold is None:
                continue
            is_chosen = candidate == chosen
            al = alarms_on(layout, candidate.configuration, candidate.threshold, quiet_period=quiet_period,
                           band=band if is_chosen else None, profile=is_chosen)
            for label, part in mine:
                if label == selection_label and candidate in configurations:
                    observed.append(float(al.hit[part.starts].mean()) if len(part.starts) else _NAN)
                    draws.append(shifted_sensitivity(al, part, fractions[label]))
                if is_chosen:
                    read = read_alarms(layout, al, part, quiet_period=quiet_period, fractions=fractions[label])
                    rows["rounds"].append(_round_row(label, round_id, setting, chosen, read, len(part.starts)))
                    rows["alarm_profile"] += alarm_profile(layout, al, part, round_id=round_id,
                                                           configuration=chosen.configuration.label(),
                                                           bootstrap_n=bootstrap_n, seed=seed, alpha=alpha)
            del al
        del band
        if chosen is None or chosen.threshold is None:
            rows["rounds"] += [_round_row(label, round_id, setting, None, None, len(part.starts))
                               for label, part in mine]
    ok = np.isfinite(np.asarray(observed, dtype="float64")) if observed else np.zeros(0, dtype=bool)
    return {"rows": rows, "observed": np.asarray(observed, dtype="float64")[ok],
            "draws": (np.column_stack(draws)[:, ok] if draws else np.zeros((readings.SURROGATE_DRAWS, 0)))}


def _round_row(label: str, round_id: str, setting: str, chosen: RoundConfiguration | None,
               read: t.Mapping[str, t.Any] | None, n_starts: int) -> dict[str, t.Any]:
    out = {"task_set": label, "round": round_id, "setting": setting,
           "configuration": None if chosen is None or chosen.threshold is None else chosen.configuration.label(),
           "threshold": _NAN if chosen is None or chosen.threshold is None else float(chosen.threshold)}
    for name in ("sensitivity", "false_alarm_rate", "chance_analytic", "chance_rate_matched", "chance_time_shift",
                 "chance_time_shift_p"):
        out[name] = _NAN if read is None else read[name]
    out["n_starts"] = int(n_starts)
    for name in ADDED_COLUMNS["rounds"]:
        out[name] = _NAN if read is None else read[name]
    return out
