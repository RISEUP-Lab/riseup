"""Sliding analysis windows swept across a longitudinal epoch series.

Sweeps a single subject's canonical epoch-level table (``epoching.py``'s
output) through ``windowing/features/circadian/*`` and ``windowing/features/descriptive.py`` to
produce the windowed classical-feature table in ``schema.py`` (one row per
window: cosinor (two variants), NPAR, descriptive columns, plus
``coverage_fraction``) --
and, alongside it, a window-level QC table (``schema.py``'s
``WINDOW_QC_COLUMNS``) reporting the quality thresholds used, the measured
valid-hour/valid-day counts, and the pass/fail decision that determined
whether a window's circadian columns were populated or set to ``NaN``.

Signal-agnostic: the caller supplies ``signal_column`` (``"enmo"`` on the
raw-sensor path, ``"steps"`` or ``"hr_avg"`` on the vendor path) -- this module has no opinion on
which epoch column feeds the circadian/descriptive features, only on how a
window's worth of that column is quality-checked and summarized.

Window length (``length``) and stride (``step_size``) are both explicit,
required parameters -- no default is baked in for either. ``length`` must be an integer number of days in
``[1, 28]`` (``ValueError`` otherwise).
``step_size`` must be a positive integer no greater than ``length``.

Placing versus bounding
-----------------------
A segmentation does two separable jobs. This module takes
**both** from the coverage blocks ``windowing/segments.py`` computes, and adds
one rule of its own on top.

**Bounding** -- *where may a window not cross?* From ``segments.py``, via ``max_gap_days``. A window must lie wholly inside one
coverage block; one that spans a gap wider than the caller's budget is **not
emitted at all**.

**Placing** -- *where does window 0 start?* At **each block's own first day**,
and the stride restarts at the next block -- the arithmetic of
``segments.enumerate_windows`` (``first_date + k * step_size``), so the two
halves of ``windowing/`` place windows identically at every ``step_size``.

**The one rule kept here** is ``tables/daily.complete_day_range``'s, applied
**per block**: each block's first midnight is rounded
**up** and its last **down**, and a window is placed only inside that range.
A half-recorded boundary day is a day whose denominator is wrong, and
averaging over it misstates activity -- which matters to every number this
module computes. Coverage blocks *keep* partial boundary days and let the
mask record them, which is right for
a tensor and wrong for an average. So at either end of **every** block a
window the DL path places on a partial day is absent here, and every window
that **is** here is one the DL path also enumerates: the classical grid is a
subset of the DL grid, never a shifted copy of it.

Interior block boundaries are not whole days. A block ends wherever a *session* ends or a *gap* begins, and
the device stops mid-day in both cases -- an E4 deployment starts at 14:00, a
Fitbit comes off for charging at 16:00 -- so the day either side of an
interior boundary is partial exactly as the recording's ends are. On a store
of two-day deployments many short windows would start on a session's partial
first day, and on a diurnal signal a half-day ``mean`` is biased by the hours
it happens to cover; hence the clip is per block.

Without bounding a window could span an arbitrary hole. Measured on the
synthetic AoU store without it: 688 of 13,722 windows (5.0 %) spanned a gap. Every one of them already failed
circadian QC -- a missing day is an invalid day, so the valid-day criterion
was accidentally doing bounding's job for the circadian columns -- but
``mean``/``sd``/``cv`` are computed regardless of ``qc_pass``, and those were
real numbers describing weeks that did not happen. Two consecutive windows
could report identical means because the days they differed by were both
empty; a window labelled "the week of 31 July" could be built entirely from
August.

**Why drop rather than flag, when the DL path keeps the same gaps?** A scalar
cannot carry a mask; an array can. ``windowing/dense.py`` hands a model
``values`` **and** ``mask``, so a blank day is representable and a bridged gap
becomes an all-masked day token it can condition on. A single ``mean`` has no
room to say "three of these days do not exist", so once it leaves this table
it is indistinguishable from an honest one. Same principle -- *absence must
not look like data* -- opposite mechanics.

**Why anchoring per block still lets blocks keep their partial days.** Blocks
keep partial boundary days. Anchoring at a block's first day and *then*
clipping to the complete-day range keeps that intact -- the clip is what
discards the partial day, and it is applied after placement rather than
instead of it. What anchoring moves is only where the stride restarts, which
at ``step_size=1`` is nowhere.

One-day windows, and what "not applicable" means
------------------------------------------------
``length=1`` is legal. It is the natural unit of the primary
task's forecasting target, of a per-day descriptive series, and of a device
whose battery cannot outlast two days -- and ``windowing/segments.py``, built
later, already enumerates one-day windows, so the two halves of ``windowing/``
would otherwise disagree about whether such a window exists.

What a one-day window cannot carry is a circadian estimate. The project floor
is that circadian features are not reportable below 5 valid days
(``MIN_ALLOWED_MIN_VALID_DAYS_PER_WINDOW``), and a
window spans at most ``length`` days -- so whenever
``length < min_valid_days_per_window`` **no window in the sweep can reach the
threshold, and that is known before a single epoch is read.**

That is reported as :data:`QC_REASON_CIRCADIAN_NOT_APPLICABLE`, which
**replaces** ``INSUFFICIENT_VALID_DAYS`` rather than joining it. The
distinction is the point:

- ``INSUFFICIENT_VALID_DAYS`` -- *"I measured your window and it did not have
  enough valid days."* A data-quality outcome. More wear time would change it.
- ``CIRCADIAN_NOT_APPLICABLE`` -- *"Interdaily Stability is defined between
  days; you gave me one."* A category error, not a failure. No amount of data
  changes it; only a longer ``length`` does.

Both leave the circadian columns ``NaN`` and ``qc_pass=False`` -- ``qc_pass``
keeps its existing meaning exactly, *"the circadian columns on this row are
populated and usable"*, so no consumer filtering on it changes behaviour. What
changes is that a reader of ``qc_fail_reasons`` can now tell a broken
recording from a deliberately narrow sweep. ``mean``/``sd``/``cv`` are
computed as always, and ``n_valid_days``/``n_populated_profile_bins`` are
still reported as the measurements they are.

Must also accept externally supplied window-boundary tables (fixed-length
sweep is one mode, not the only one) so that future label-defined hot/cold
windows can be swept the same way once that labelling logic exists
elsewhere. This module computes *features over* a
window; it must never define what a hot or cold window *is* -- that
decision is explicitly out of scope here and
belongs wherever episode/window labels are eventually defined, upstream of
``labeling.py``. The ``window_boundaries`` parameter below is that stubbed
interface: present in the signature, but ``NotImplementedError`` if
supplied, since no such upstream labelling logic exists yet.

Cosinor is computed **twice per window**, as two explicitly-named variants
of the same model on the same data -- ``cosinor_profile_*`` (fitted to the
24-bin mean diurnal profile) and ``cosinor_series_*`` (fitted to the full
sequential hourly series, GGIR's own formulation). Their rhythm parameters
agree closely; their ``r2`` values do not, and only the series-based one is
reportable as variance explained. The input transform
(``cosinor_transform``, required -- GGIR's ``log(mg + 1)`` for ENMO, ``log1p``
or ``raw`` for a count) is applied to the
hourly matrix once, before the profile is derived from it, and applies to
**cosinor only** -- see ``windowing/features/circadian/cosinor.py`` for all of this.

Sliding-window mechanics (calendar-day bucketing, the ``length``/``step_size``
sweep, ``coverage_fraction``) are hand-rolled pandas/date arithmetic, not
``skdh``: this operates on the
already clock-aligned *epoch table*, not a fixed-sample-count windowing
operation over a raw signal array, which is what ``skdh``'s own windowing
utilities (``GetDayWindowIndices``, ``skdh.utility.windowing``) actually
assume. Feature *values* computed inside each window still follow the
per-family decisions already made elsewhere: ``windowing/features/descriptive.py``
wraps ``skdh``; ``windowing/features/circadian/*`` is hand-rolled (no cosinor or van
Someren IS/IV/RA anywhere in ``skdh``, confirmed by inspecting
``skdh.features.lib``/``skdh.utility`` directly). The three reference
implementations that do exist -- GGIR (R), pyActigraphy and ADA -- each need an
environment of their own (pyActigraphy pins ``numba<=0.57.1``, so Python < 3.12;
ADA pins ``numpy~=2.3``), none handles missing hours the way this sweep needs,
and all three were run beside these estimators on shared inputs. Where the estimators
here depart from GGIR, the departure is stated at the point of departure: see
``compute_is`` (each hour of day weighted by its own count of observations),
``compute_iv`` (a difference only between two observed adjacent hours) and
``cosinor.BIN_CENTRE_H`` (an hourly bin placed at the centre of its hour).

QC design and rationale
------------------------
Three thresholds gate whether a window's circadian columns are populated,
each an explicit, named, overridable parameter (never silently hardcoded):

- ``min_wear_fraction_per_hour`` (default 0.5): the fraction of an
  hour-of-day bucket's epochs that must have ``wear_flag=True`` for that
  hour to count as "valid." This project's own epoch-level ``wear_flag``
  (from ``nonwear.py``'s ``AccelThresholdWearDetection``, which decides in
  60-minute windows stepped every 15 minutes) places a wear/doff transition at a 15-minute
  boundary that need not be a clock-hour one, so a strict 100% threshold
  would reject an unavoidable boundary hour outright. A simple majority is proposed here as a
  defensible default -- flagged explicitly as this project's own proposal,
  not a cited external standard, since GGIR (below) doesn't document a
  sub-day threshold at all. A raw-sensor store's coarser table takes the same
  share for its own ``wear_flag`` (``sensors_extraction.extract_canonical_tables``),
  and averages ``enmo``, ``hr_avg`` and ``eda_scl_mean`` over worn minutes, so
  sweeping its 3600 s table gives the hourly matrix the 60 s table gives
  (``methods/rhythmometry.md`` says what still differs). It must be a share
  from 0 to 1 (``tables/epochs.check_min_valid_fraction``): above 1 no hour
  could be valid. At 0 every hour is valid except one whose every epoch's wear
  is unknown.
- ``min_valid_hours_per_day`` (default 16): a calendar day is a "valid day"
  when its **wear time** -- worn epochs times the epoch length -- reaches this
  many hours (``tables/daily.daily_validity``, the definition the canonical
  ``daily`` table uses too). That is GGIR's own count, not a count of valid
  clock hours: ``g.analyse.perday`` computes
  ``nvalidhours = length(which(val == 0)) / (3600 / ws3)`` and compares it with
  ``includedaycrit`` ("Numeric (default = 16). Minimum required number of valid
  hours in calendar day", GGIR's parameter reference), so the default is
  GGIR's. At 3600 s an hour is one epoch and the two counts coincide. It
  must be a whole number from 1 to 24
  (``tables/daily.check_min_valid_hours_per_day``): at 0 a day with no wear
  inside a block would count towards a window's valid days, and above 24 no
  day could be valid.
- ``min_valid_days_per_window`` (default 7, hard floor 5): a window needs
  this many valid days (out of however many it spans) to pass QC -- a
  direct implementation of this project's "circadian features need >=7 days
  of valid data to be considered reliable" requirement. GGIR's
  ``ndayswindow = 7`` is not its source: that parameter is the window, in
  days, of ``g.impute``'s data-masking strategies 3 and 5. A window with
  ``length < min_valid_days_per_window``
  can never pass (it can't contain more valid days than it spans), so
  ``sweep_windows`` warns rather than silently emitting all-NaN circadian
  rows; a window with e.g. ``length=10`` but only 5 valid days also fails,
  since the requirement is about days actually measured as valid, not
  merely a long enough span. Values below
  ``MIN_ALLOWED_MIN_VALID_DAYS_PER_WINDOW`` (5) raise ``ValueError``: 5
  days is this project's explicit floor, below which circadian estimates are not reportable at all.
  It exists so a short pilot recording -- six complete calendar days,
  say -- can still exercise the circadian path under an explicit,
  recorded relaxation, without the 7-day standard quietly moving.
- ``min_populated_profile_bins`` (default 16): how many of the 24
  hour-of-day bins in the window's mean diurnal profile must be populated.
  A bin is empty only when that hour was invalid on *every* valid day in
  the window -- a charging routine, a shower slot, a consistent work rule
  -- which ``min_valid_hours_per_day`` cannot see, since it allows a day to
  miss up to 8 hours without caring *which* 8. 16 is ``ceil(2/3 * 24)``, a
  two-thirds share chosen by this project after the share GGIR requires for
  circadian-rhythm analysis, ``includecrit.part6 = c(2/3, 2/3)``. That GGIR
  parameter is a different quantity -- the minimum fraction of valid data in
  each day's waking window and in its sleep window -- so this criterion is
  the package's own, not GGIR's. The measured count is reported as
  ``n_populated_profile_bins`` in the QC table, so a NaN circadian row is
  always explainable from that table alone.
- ``timezone`` (default ``None``): a fourth criterion, DST. A local
  calendar day containing a DST transition is not 24 hours long, so its
  hour-of-day bins do not mean what every estimator here assumes they mean
  -- one bin is empty or doubly-filled, and phase estimates on either side
  of the transition are offset by the shift. Given the recording's IANA
  timezone, ``timebase.py`` identifies those days and any window containing
  one is marked ``dst_affected`` and fails ``qc_pass``. ``None`` means the
  check was **not run** (``timezone`` null in the QC table), which is not
  the same as a window known clean.

  **Not applicable to AoU, by construction**.
  The criterion needs *which dates* held a transition, and that is a property
  of a zone. AoU's ``timestamp`` is already the participant's local wall clock,
  so no
  conversion is needed or possible -- but the CDR records no per-participant
  zone, the cohort spans several US zones, and one ``timezone`` for the whole
  cohort would be a guess. So every AoU sweep runs with ``timezone=None``:
  ``timezone`` is null and ``dst_affected`` is ``False`` on every AoU window,
  and the ~4 % of windows the criterion would remove elsewhere stay in.
  (US transition *dates* are federally uniform outside Arizona and Hawaii, so
  a single DST-observing US zone would flag the right dates for most of the
  cohort and spurious ones for the rest -- an option recorded here, not
  adopted.)

**On the DST criterion specifically.** This is stricter than GGIR,
deliberately. GGIR (version 3.3-2) keeps a transition day and realigns its
series before the cosinor, IS and IV: ``apply_cosinor_IS_IV_Analyses`` drops
the epochs whose clock time comes twice and puts an hour of missing values
where the clocks skipped one. It has no parameter that leaves the day out.
This package computes, flags and excludes, since a study keyed on circadian
phase compares clock hours from one day to the next. The cost is worth stating: at ``length=7, step_size=1`` a
single transition day sits inside 7 consecutive windows, so two transitions
a year cost roughly 14 windows per participant-year (~4%).

Failure is reported by name in ``qc_fail_reasons``, and the two kinds
differ in what happens to the feature row:

===============================  ====================  =====================
``qc_fail_reasons``              ``qc_pass``           circadian columns
===============================  ====================  =====================
``CIRCADIAN_NOT_APPLICABLE``     ``False``             ``NaN`` (**not asked**)
``INSUFFICIENT_VALID_DAYS``      ``False``             ``NaN`` (not computable)
``INSUFFICIENT_PROFILE_BINS``    ``False``             ``NaN`` (not computable)
``DST_TRANSITION``               ``False``             **populated** (computable, non-standard)
``""`` (empty)                   ``True``              populated
===============================  ====================  =====================

``CIRCADIAN_NOT_APPLICABLE`` is exclusive of the two measured reasons -- it is
emitted **instead of** them, never alongside -- because they would describe
checks that never meaningfully ran. ``DST_TRANSITION`` is orthogonal to all
three and can accompany any of them: a 23-hour day is a fact about the
window's clock, and it still distorts the descriptive columns even where no
circadian estimate was attempted.

Keeping a DST window's values populated is what makes "flag and exclude"
auditable rather than destructive: the numbers stay inspectable, and
``qc_pass=False`` is the instruction not to use them in primary circadian
analysis.

**Consecutive-days is deliberately not required** by default, mirroring
GGIR's own silence on a consecutive-day criterion for IS/IV specifically
(checked directly against GGIR's parameter reference). This is a
deliberate choice, not an oversight: :func:`compute_daily_validity` is
exposed publicly (not just used internally) precisely so a future
consecutive-run rule could be layered on top by a caller, without needing
to change this module's internals.

**NaN-out scope on a QC-failing window**: only
the circadian columns (``cosinor_profile_*``/``cosinor_series_*``/``IS``/
``IV``/``L5``/``L5_onset``/``M10``/``M10_onset``/``RA``) are set to ``NaN``,
and only for the two *not-computable* reasons in the table above.
``mean``/``sd``/``cv`` (``windowing/features/descriptive.py``) are always
computed from the window's worn epochs regardless of ``qc_pass`` -- the
>=7-day reliability rule is specifically about circadian-rhythm validity,
which plain descriptive statistics have no equivalent minimum-length
requirement for. A window still gets exactly one row in *both* output
tables regardless of ``qc_pass`` -- ``qc_df`` always reports what it
measured, ``features_df`` never drops a row for failing QC.

Not implemented here (separate, not-yet-scoped work): aggregating
``sensors/accelerometer/sleep_episodes.py``'s ``sleep_episodes`` (mean TST/WASO/sleep_efficiency,
mean onset/offset/midpoint under a ``time_of_day_mode``) into the windowed
feature table. This module only sweeps the epoch-level table.

"""

import warnings
from dataclasses import dataclass
from typing import Any, NamedTuple

import numpy as np
import pandas as pd

from riseup.preprocessing import schema, timebase

# The day-level functions live in tables/daily.py: a calendar day is a
# calendar unit, so "was this day valid?" is canonical and cannot depend on
# the window configuration. They are imported by name, never through a
# private alias, so it stays plain which module owns them. The dependency runs
# one way only: windowing -> tables.
from riseup.preprocessing.tables.epochs import check_min_valid_fraction
from riseup.preprocessing.tables.reduce import single_or_none
from riseup.preprocessing.tables.daily import (  # noqa: F401  (re-exported)
    DEFAULT_MIN_VALID_HOURS_PER_DAY,
    DEFAULT_MIN_WEAR_FRACTION_PER_HOUR,
    HOURLY_WEAR_RULES,
    build_daily_table,
    check_min_valid_hours_per_day,
    complete_day_range,
    compute_daily_validity,
    daily_validity,
    hourly_summary,
    validate_single_subject,
)
from riseup.preprocessing.windowing.features.circadian.cosinor import (
    apply_transform,
    check_transform_applies,
    fit_cosinor_profile,
    fit_cosinor_series,
)
from riseup.preprocessing.windowing.features.circadian.nonparametric import (
    compute_is,
    compute_iv,
    compute_l5_m10,
    ra_from_l5_m10,
)
from riseup.preprocessing.windowing import segments
from riseup.preprocessing.tables import coverage as coverage_table
from riseup.preprocessing.windowing.features.descriptive import descriptive_stats
from riseup.preprocessing.schema import (
    WINDOW_QC_COLUMNS,
    WINDOW_QC_DTYPES,
    WINDOWED_FEATURE_COLUMNS,
    WINDOWED_FEATURE_DTYPES,
)

# 1 rather than 2. A one-day window is the natural unit of
# the primary task's forecasting target, of a per-day descriptive series, and
# of a device whose battery cannot outlast two days (an E4 runs about two days
# on one charge). The circadian family is not applicable at that length -- which
# is reported as such rather than as a failed measurement; see
# QC_REASON_CIRCADIAN_NOT_APPLICABLE below.
MIN_LENGTH_DAYS = 1
MAX_LENGTH_DAYS = 28

DEFAULT_MIN_VALID_DAYS_PER_WINDOW = 7
# Hard floor below which circadian features are not reported at all, however
# the caller configures the sweep. See the module docstring's QC section.
MIN_ALLOWED_MIN_VALID_DAYS_PER_WINDOW = 5
# ceil(2/3 * 24): this package's own criterion, a two-thirds share after GGIR's
# includecrit.part6 = c(2/3, 2/3), which is a different quantity (the valid
# fraction of each day's waking and sleep windows). See the module docstring.
DEFAULT_MIN_POPULATED_PROFILE_BINS = 16
PROFILE_BINS = 24

#: The named rules for which epochs enter ``mean``/``sd``/``cv``.
#:
#: Named and **undefaulted**, for the reason
#: :data:`tables.daily.HOURLY_WEAR_RULES` is. This gate is the *descriptive*
#: family's own, and it is deliberately not the one the circadian family uses,
#: which keeps its wear-gated hourly -> daily cascade (see ``descriptive_gate``
#: on :func:`sweep_windows`).
#:
#: ``"worn"``
#:     ``wear_flag.fillna(False)``. The behaviour this module had.
#:
#: ``"observed"``
#:     ``values.notna() & wear_flag.fillna(True)`` -- an epoch contributes when
#:     it carries a value and the source has **not** positively reported
#:     non-wear.
#:
#: 🛑 **Why ``"worn"`` was wrong, and why ``fillna(True)`` is not the mirror
#: mistake.** ``wear_flag`` has three states, and ``False`` is the only one that
#: is a *measurement* of non-wear; ``<NA>`` is the **absence** of a measurement
#: (``schema.WEAR_FLAG_STATES``). ``fillna(False)`` reads that absence as a
#: measurement, which is precisely the misreading the nullable column was
#: introduced to prevent. So for the AoU participants whose tracker has
#: no heart-rate sensor -- ``<NA>`` on every epoch they ever recorded -- the mask
#: was empty, ``descriptive_stats`` received a zero-length array, and all three
#: columns came back ``NaN``: none of such a participant's windows carried a
#: mean, against every window of a peer with **identical** step data and a
#: different watch. They contributed nothing, which is not what "descriptive features are still
#: computable for them" meant.
#:
#: ``"observed"`` still excludes a measured-``False`` epoch, so it is not "ignore
#: wear": a charging hour the vendor logged as zero steps stays out. And it
#: aligns this module with ``windowing/dense.py``, whose observed-mask is already
#: per-channel value presence for exactly this reason -- the two halves of
#: ``windowing/`` disagreed by accident rather than by argument, so a participant
#: could be in the DL tensor and absent from the classical store.
DESCRIPTIVE_GATES: tuple[str, ...] = ("worn", "observed")

#: Signal columns on which ``hourly_wear_rule="flag_or_signal"`` is permitted.
#:
#: That rule reads ``signal > 0`` as "the wrist moved", which is true of a
#: **count** and false of a continuous channel: ``enmo`` is non-zero on a desk
#: and ``hr_avg`` is non-zero whenever a reading exists, so on either an hour the
#: source positively reported as non-wear would be flipped to worn on every
#: epoch. ``tables/daily.py`` deliberately does not infer the answer from the
#: column name -- it is cross-cohort and cannot know -- so the refusal lives
#: here, at the sweep, as a declared set. A count-like column arriving with a new cohort (ActiGraph
#: ``counts``, say) is added here, and nowhere else.
COUNT_LIKE_SIGNALS: tuple[str, ...] = ("steps",)


def implausible(values: np.ndarray | pd.Series, max_signal_value: float | None) -> np.ndarray:
    """Which values exceed ``max_signal_value``: failed measurements, to be nulled, never dropped.

    The one definition of the plausibility bound (``max_signal_value``), read by
    :func:`sweep_windows` and by the online stream's day features
    (``windowing/features/day.py``), so both null the same hours. ``None`` is no
    bound; a missing value is never implausible.

    Returns
    -------
    numpy.ndarray
        Boolean, of ``values``' shape.
    """
    numbers = pd.to_numeric(pd.Series(np.ravel(values)), errors="coerce").to_numpy(dtype="float64", na_value=np.nan)
    if max_signal_value is None:
        return np.zeros(np.shape(values), dtype=bool)
    if not np.isfinite(max_signal_value):
        raise ValueError(f"max_signal_value must be finite or None, got {max_signal_value!r}")
    with np.errstate(invalid="ignore"):
        return (numbers > float(max_signal_value)).reshape(np.shape(values))

_NAN_CIRCADIAN_FEATURES: dict[str, float] = {
    "cosinor_profile_mesor": np.nan,
    "cosinor_profile_amplitude": np.nan,
    "cosinor_profile_acrophase_h": np.nan,
    "cosinor_profile_r2": np.nan,
    "cosinor_series_mesor": np.nan,
    "cosinor_series_amplitude": np.nan,
    "cosinor_series_acrophase_h": np.nan,
    "cosinor_series_r2": np.nan,
    "IS": np.nan,
    "IV": np.nan,
    "L5": np.nan,
    "L5_onset": np.nan,
    "M10": np.nan,
    "M10_onset": np.nan,
    "RA": np.nan,
}

#: Named QC criteria, reported in the window QC table's ``qc_fail_reasons``.
#: The first two mean the circadian estimate is not computable (its columns
#: are NaN); ``DST_TRANSITION`` means it is computable but the window's local
#: clock is non-standard, so its columns stay populated. See ``schema.py``.
QC_REASON_INSUFFICIENT_VALID_DAYS = "INSUFFICIENT_VALID_DAYS"
QC_REASON_INSUFFICIENT_PROFILE_BINS = "INSUFFICIENT_PROFILE_BINS"
QC_REASON_DST_TRANSITION = "DST_TRANSITION"
#: The window is **too short for the circadian question to be asked at all**,
#: which is not the same as having asked it and failed. Emitted when
#: ``length < min_valid_days_per_window``: a window spans at most ``length``
#: valid days, so the threshold cannot be met by any window in the sweep, and
#: that is arithmetic known before a single epoch is read. It therefore
#: **replaces** the two measured reasons rather than joining them -- reporting
#: INSUFFICIENT_VALID_DAYS here would describe a measurement that never
#: happened, which is exactly the "absence must not look like data" failure
#: this package guards against, in its mirror form: a
#: non-question must not look like a failed answer.
QC_REASON_CIRCADIAN_NOT_APPLICABLE = "CIRCADIAN_NOT_APPLICABLE"


def circadian_applies(length: int, min_valid_days_per_window: int) -> bool:
    """Whether the circadian question can be asked of ``length``-day windows at all.

    A window spans at most ``length`` valid days, so below
    ``min_valid_days_per_window`` no window can meet the threshold, and every
    row reports :data:`QC_REASON_CIRCADIAN_NOT_APPLICABLE` instead of the two
    measured reasons: arithmetic on the settings, known before an epoch is read.
    """
    return length >= min_valid_days_per_window


def check_sweep_settings(
    *,
    length: int,
    step_size: int,
    signal_column: str,
    max_gap_days: int,
    descriptive_gate: str,
    hourly_wear_rule: str,
    max_signal_value: float | None,
    min_valid_days_per_window: int,
    min_populated_profile_bins: int,
    timezone: str | None,
    cosinor_transform: str,
) -> None:
    """Refuse the sweep settings that would fail every participant, before an epoch is read.

    Every rule here reads the settings alone, so a setting that breaks one fails
    each participant's :func:`sweep_windows` in turn. ``sweep_windows`` calls this
    first, and a runner calls it on its arguments, so a cohort-scale sweep is
    refused in a second, as bad arguments, rather than after every batch has
    failed. The parameters are :func:`sweep_windows`' own, which documents each;
    the rules:

    - ``length`` in [:data:`MIN_LENGTH_DAYS`, :data:`MAX_LENGTH_DAYS`] days, and
      ``0 < step_size <= length``;
    - ``max_gap_days`` not negative;
    - ``descriptive_gate`` in :data:`DESCRIPTIVE_GATES`, ``hourly_wear_rule`` in
      ``tables.daily.HOURLY_WEAR_RULES`` (neither has a default);
    - ``signal_column`` not a canonical ``epochs`` column that holds no numbers
      (``schema.EPOCH_DTYPES``: the key, ``timestamp``, ``source``,
      ``wear_flag``, ``sleep_stage``): a window's mean, sd and cv need numbers.
      A column outside the canonical ones is a Python caller's own, and is
      checked against the epochs it is given (:func:`sweep_windows`);
    - ``signal_column`` not in ``schema.NON_AGGREGABLE_SIGNALS``: a window's mean,
      sd and cv of a deviation about each epoch's own mean is another quantity;
    - ``hourly_wear_rule="flag_or_signal"`` on :data:`COUNT_LIKE_SIGNALS` only: it
      reads ``signal > 0`` as worn, true of a count and not of a continuous channel;
    - ``max_signal_value`` finite or ``None`` (``None`` says "no bound"; NaN or
      infinity would say it by accident);
    - ``min_valid_days_per_window`` at least
      :data:`MIN_ALLOWED_MIN_VALID_DAYS_PER_WINDOW`: below that, circadian estimates
      are not reportable at all;
    - ``min_populated_profile_bins`` in [1, :data:`PROFILE_BINS`];
    - ``timezone`` ``None`` or an IANA name (``timebase.validate_timezone``);
    - ``cosinor_transform`` one whose unit ``signal_column`` has
      (``cosinor.check_transform_applies``): GGIR's log(mg + 1) on a step count is
      log(1000x + 1), which no reference uses.

    Raises
    ------
    ValueError
        The rule broken, naming the setting.
    zoneinfo.ZoneInfoNotFoundError
        An unknown ``timezone`` (a ``KeyError``, as ``timebase.validate_timezone``
        raises it).
    """
    if length < MIN_LENGTH_DAYS or length > MAX_LENGTH_DAYS:
        raise ValueError(f"length must be an integer in [{MIN_LENGTH_DAYS}, {MAX_LENGTH_DAYS}] days, got {length!r}")
    if step_size <= 0 or step_size > length:
        raise ValueError(f"step_size must satisfy 0 < step_size <= length ({length}), got {step_size!r}")
    if max_gap_days < 0:
        raise ValueError(f"max_gap_days must be non-negative, got {max_gap_days!r}")
    if descriptive_gate not in DESCRIPTIVE_GATES:
        raise ValueError(
            f"unknown descriptive_gate {descriptive_gate!r}; expected one of "
            f"{list(DESCRIPTIVE_GATES)}. There is deliberately no default: see "
            "windowing/classical.DESCRIPTIVE_GATES."
        )
    if hourly_wear_rule not in HOURLY_WEAR_RULES:
        raise ValueError(
            f"unknown hourly_wear_rule {hourly_wear_rule!r}; expected one of "
            f"{list(HOURLY_WEAR_RULES)}. There is deliberately no default: see "
            "tables/daily.HOURLY_WEAR_RULES."
        )
    if signal_column in schema.EPOCH_DTYPES:
        dtype = pd.api.types.pandas_dtype(schema.EPOCH_DTYPES[signal_column])
        if not pd.api.types.is_numeric_dtype(dtype) or pd.api.types.is_bool_dtype(dtype):
            raise ValueError(
                f"signal_column {signal_column!r} holds no numbers (the epochs table's {signal_column!r} is "
                f"{schema.EPOCH_DTYPES[signal_column]}), and a window's mean, sd and cv need them: sweep a measure "
                "such as 'enmo' or 'steps'"
            )
    if signal_column in schema.NON_AGGREGABLE_SIGNALS:
        raise ValueError(
            f"signal_column {signal_column!r} is refused: a window's mean, sd and cv would "
            "aggregate it, and it is a deviation about each epoch's own mean, so the "
            "result is a different, smaller quantity under the same name "
            "(schema.NON_AGGREGABLE_SIGNALS). Sweep 'enmo' instead."
        )
    if hourly_wear_rule == "flag_or_signal" and signal_column not in COUNT_LIKE_SIGNALS:
        raise ValueError(
            f"hourly_wear_rule='flag_or_signal' is refused on signal_column "
            f"{signal_column!r}: the rule reads `signal > 0` as 'the wrist moved', "
            f"which holds for a count and not for a continuous channel, so on "
            f"{signal_column!r} it would flip every measured non-wear hour to worn. "
            f"Permitted columns: {list(COUNT_LIKE_SIGNALS)} "
            "(windowing/classical.COUNT_LIKE_SIGNALS). Use hourly_wear_rule='flag'."
        )
    if max_signal_value is not None and not np.isfinite(max_signal_value):
        raise ValueError(
            f"max_signal_value must be finite or None, got {max_signal_value!r}"
        )
    if min_valid_days_per_window < MIN_ALLOWED_MIN_VALID_DAYS_PER_WINDOW:
        raise ValueError(
            "min_valid_days_per_window must be at least "
            f"{MIN_ALLOWED_MIN_VALID_DAYS_PER_WINDOW} days -- below that, circadian "
            f"estimates are not considered reportable at all; got {min_valid_days_per_window!r}"
        )
    if not 1 <= min_populated_profile_bins <= PROFILE_BINS:
        raise ValueError(
            f"min_populated_profile_bins must be in [1, {PROFILE_BINS}], "
            f"got {min_populated_profile_bins!r}"
        )
    timebase.validate_timezone(timezone)
    check_transform_applies(cosinor_transform, signal_column)


def sweep_windows(
    epochs: pd.DataFrame,
    *,
    length: int,
    step_size: int,
    signal_column: str,
    max_gap_days: int,
    descriptive_gate: str,
    hourly_wear_rule: str,
    max_signal_value: float | None,
    respect_sessions: bool = True,
    deployment_regime: str | None = None,
    min_wear_fraction_per_hour: float = DEFAULT_MIN_WEAR_FRACTION_PER_HOUR,
    min_valid_hours_per_day: int = DEFAULT_MIN_VALID_HOURS_PER_DAY,
    min_valid_days_per_window: int = DEFAULT_MIN_VALID_DAYS_PER_WINDOW,
    min_populated_profile_bins: int = DEFAULT_MIN_POPULATED_PROFILE_BINS,
    timezone: str | None = None,
    cosinor_transform: str,
    window_boundaries: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Sweep a single subject's epoch table into windowed features + QC.

    Parameters
    ----------
    epochs : pd.DataFrame
        A single subject's canonical epoch-level table (single
        ``participant_id``/``epoch_length_s``/``source`` -- ``ValueError``
        otherwise, matching ``sensors/accelerometer/sleep_episodes.py``'s
        ``aggregate_sleep_episodes`` validation style). Sorted by
        ``timestamp`` internally, so the caller's row order (and any
        shard-concatenation order) doesn't matter.
    length : int
        Window length in days. Required, no default. Must be in
        ``[1, 28]`` -- ``ValueError`` otherwise (:data:`MIN_LENGTH_DAYS` says
        why the lower bound is 1). Below
        ``min_valid_days_per_window`` the circadian family is reported
        **not applicable** rather than failed; see the module docstring.
    step_size : int
        Sweep stride in days. Required, no default. Must satisfy
        ``0 < step_size <= length`` -- ``ValueError`` otherwise.
    signal_column : str
        Epoch column to run cosinor/NPAR/descriptive feature extraction
        on (e.g. ``"enmo"``). Must be a column of ``epochs``.
    max_gap_days : int
        The longest run of *missing* days a window may bridge. **Required, no
        default**, and cohort-specific: a Fitbit user who skips
        a charging day wants this above 0, while an episodic study's holes of a
        year or more between deployments want it far below that. ``0`` refuses any window containing a day
        with no epochs at all.

        Passed straight to ``segments.find_coverage_blocks``; see *Placing
        versus bounding* above for what it does and does not change. Required
        rather than defaulted for the same reason a canonical build's wear
        rule is: it is a scientific choice about the cohort, and a
        default would make the unbounded reading -- the one that reports a
        mean over a hole -- what a caller gets by accident.
    descriptive_gate : str
        Which epochs enter ``mean``/``sd``/``cv``: a member of
        :data:`DESCRIPTIVE_GATES`. **Required, no default** -- it decides what
        those three columns are a statistic *of*, and for a cohort with
        undetermined wear it decides whether a participant appears in the store
        at all. See :data:`DESCRIPTIVE_GATES` for why.

        It gates the descriptive family **only**. The circadian family keeps its
        own wear-gated hourly -> daily cascade, because a cosinor fit is a claim
        about a 24-hour rhythm and does need the device to have been on the
        wrist overnight. The two families gating differently is the design, not
        an inconsistency.
    hourly_wear_rule : str
        How an hour's wear is derived on the *circadian* route: a member of
        :data:`tables.daily.HOURLY_WEAR_RULES`, forwarded to
        ``tables.daily.hourly_summary``. **Required, no default.** Note that the
        canonical ``daily`` table is pinned to ``"flag"`` and is unaffected by
        this parameter -- the sweep may take a more permissive view than the
        table without either having to rebuild the other.

        ``"flag_or_signal"`` is **refused** unless ``signal_column`` is in
        :data:`COUNT_LIKE_SIGNALS`: on a continuous channel it would flip every
        measured non-wear hour to worn, and ``tables/daily.py`` deliberately
        leaves that judgement to its caller.
    max_signal_value : float or None
        Ceiling above which a ``signal_column`` value is treated as a **failed**
        measurement and nulled before anything is computed. ``None`` means no
        bound. **Required, no default**, so a cohort with no known artefact has
        to say so rather than inherit silence.

        Deliberately generic rather than a steps constant: this module is
        cross-cohort and must not import from a cohort's pathway, so the caller
        supplies the number (a physiological ceiling for hourly steps; ``None``
        for ``enmo``).

        The value is **nulled, not dropped**, and applied once before the hourly
        summary, so it reaches both routes. An hour reporting hundreds of
        thousands of steps is not an extreme measurement but a
        failed one, so removing the value while keeping the hour is the truthful
        act -- the same reasoning ``temp_avg``'s plausible-temperature bound applies.
        One such hour moves a 168-hour ``mean`` many-fold and
        contaminates 7 consecutive windows at ``step_size=1``, none of which
        ``qc_pass`` can flag, because ``qc_pass`` measures coverage and never
        values. The count of nulled epochs reaches the QC row as
        ``n_epochs_implausible``.
    respect_sessions : bool, optional
        Forwarded to ``segments.find_coverage_blocks``. When True (default) a
        session boundary breaks a block even with no gap in the dates, which
        is what keeps two abutting E4 deployments from becoming one window.
    deployment_regime : str, optional
        The cohort's declared regime, from
        ``io/canonical.dataset_deployment_regime``. Forwarded to
        ``segments.find_coverage_blocks``, whose only use for it is to refuse
        ``respect_sessions=False`` on an ``"episodic"`` cohort -- where a window
        spanning two deployments would be two observations with a study calendar
        imputed between them. ``None`` (default) is a root that declares none,
        and permits anything. It changes no value this function computes.
    min_wear_fraction_per_hour, min_valid_hours_per_day, min_valid_days_per_window, min_populated_profile_bins
        QC thresholds -- see module docstring for defaults and rationale.
        ``min_valid_days_per_window`` must be at least
        ``MIN_ALLOWED_MIN_VALID_DAYS_PER_WINDOW`` (5); passing ``length``
        below it is allowed but warns, since the circadian family is then
        not applicable to the sweep at all and only the descriptive columns
        will be populated (``QC_REASON_CIRCADIAN_NOT_APPLICABLE``).
        ``min_populated_profile_bins`` must be in ``[1, 24]``.
    timezone : str or None, optional
        IANA timezone name for this recording, e.g. ``"Europe/London"`` --
        the recording's declared ``RecordingTimezone``, surfaced by
        ``sensors_extraction.extract_epochs`` as ``provenance["timezone"]``. Used
        only to identify DST transitions (``timebase.py``), under the
        one-timezone-per-recording assumption documented there. ``None``
        (default) means the DST check is **not run**: the QC table's
        ``timezone`` is null and ``dst_affected`` is False because nothing
        was checked, which is not the same as a window known to be clean.
    cosinor_transform : {"log_mg_plus_1", "log1p", "raw"}
        Input transform applied before **cosinor only** (never to NPAR or
        descriptive features -- see ``windowing/features/circadian/cosinor.py`` for
        why, and for what it does to MESOR/amplitude units). **Required, no
        default**: the transform is a
        statement about the column's unit, and ``"log_mg_plus_1"`` -- GGIR's own,
        **for ENMO in g** -- is refused on any other column
        (``cosinor.TRANSFORM_SIGNALS``), so a default was one that only ENMO
        could take. A count such as ``steps`` takes ``"log1p"`` or ``"raw"``.
        Recorded per row in the feature table's ``cosinor_transform`` column.
    window_boundaries : pd.DataFrame or None
        Stubbed interface for a future externally-supplied window-boundary
        sweep mode. ``None`` (default) runs
        the fixed-length sweep below -- the only implemented mode.
        Non-``None`` raises ``NotImplementedError`` rather than being
        silently ignored.

    Returns
    -------
    tuple[pd.DataFrame, pd.DataFrame]
        ``(features_df, qc_df)``, matching ``schema.py``'s
        ``WINDOWED_FEATURE_COLUMNS``/``_DTYPES`` and
        ``WINDOW_QC_COLUMNS``/``_DTYPES`` respectively. Linked 1:1 by
        ``(participant_id, window_start, window_end)``. Both empty (0 rows,
        correctly typed) if ``epochs`` is empty, spans fewer than ``length``
        complete calendar days, or holds no coverage block long enough to
        contain one window -- none of which is a ``ValueError``.

        A window that would cross a coverage block is **absent**, not
        flagged: it has no row in either table. Bounding removes rows rather
        than producing ``NaN``, so unlike the QC criteria there is nothing to
        record per row -- which is why ``max_gap_days`` lives in the feature
        store's ``config.json`` (``io/features.py``) rather than in
        ``WINDOW_QC_COLUMNS``.

    Raises
    ------
    ValueError
        A setting :func:`check_sweep_settings` refuses, a
        ``min_valid_hours_per_day`` of 0 or below, above 24 or not whole
        (``tables.daily.check_min_valid_hours_per_day``), or a
        ``min_wear_fraction_per_hour`` below 0 or above 1
        (``tables.epochs.check_min_valid_fraction``), all checked first,
        before ``epochs`` is read; ``epochs`` holding more than one
        participant, or no ``signal_column``.
    TypeError
        A ``min_valid_hours_per_day`` or ``min_wear_fraction_per_hour`` that is
        not a number.
    zoneinfo.ZoneInfoNotFoundError
        An unknown ``timezone``.
    NotImplementedError
        ``window_boundaries`` given.
    """
    check_sweep_settings(
        length=length, step_size=step_size, signal_column=signal_column, max_gap_days=max_gap_days,
        descriptive_gate=descriptive_gate, hourly_wear_rule=hourly_wear_rule, max_signal_value=max_signal_value,
        min_valid_days_per_window=min_valid_days_per_window, min_populated_profile_bins=min_populated_profile_bins,
        timezone=timezone, cosinor_transform=cosinor_transform,
    )
    # A whole number of hours from 1 to 24 (tables.daily's rule, defined there): at 0 a day with no wear is valid.
    check_min_valid_hours_per_day(min_valid_hours_per_day)
    # A share from 0 to 1, by the same rule the raw-sensor builds and the daily table apply to theirs.
    check_min_valid_fraction(min_wear_fraction_per_hour, name="min_wear_fraction_per_hour")
    circadian_applicable = circadian_applies(length, min_valid_days_per_window)
    if not circadian_applicable:
        warnings.warn(
            f"length={length} is below min_valid_days_per_window="
            f"{min_valid_days_per_window}, so the circadian family is not "
            "applicable to this sweep (a window spans at most `length` valid "
            f"days). Every row will carry qc_fail_reasons="
            f"{QC_REASON_CIRCADIAN_NOT_APPLICABLE!r} and NaN circadian columns. "
            "The descriptive columns (mean/sd/cv) are unaffected and are "
            "computed as usual -- this is a sweep that answers a narrower "
            "question, not a failed one.",
            UserWarning,
            stacklevel=2,
        )
    if window_boundaries is not None:
        raise NotImplementedError(
            "externally supplied window_boundaries is not yet implemented -- "
            "hot/cold window definitions are not decided"
        )

    empty_features = pd.DataFrame(columns=WINDOWED_FEATURE_COLUMNS).astype(WINDOWED_FEATURE_DTYPES)
    empty_qc = pd.DataFrame(columns=WINDOW_QC_COLUMNS).astype(WINDOW_QC_DTYPES)

    if epochs.empty:
        return empty_features, empty_qc

    if signal_column not in epochs.columns:
        raise ValueError(f"signal_column {signal_column!r} not found in epochs columns")
    validate_single_subject(epochs)

    participant_id = epochs["participant_id"].iloc[0]
    epoch_length_s = int(epochs["epoch_length_s"].iloc[0])
    source = epochs["source"].iloc[0]
    epochs = epochs.sort_values("timestamp").reset_index(drop=True)

    # THE PLAUSIBILITY BOUND, applied ONCE and here. Both routes
    # out of the epoch table read `signal_column` -- `hourly_summary` below for
    # the circadian family, and the window slice further down for the descriptive
    # one -- so nulling at this single point is what keeps them from disagreeing
    # about which values are real. Nulled rather than dropped: the hour is still
    # an hour, and the coverage denominators must keep counting it.
    nulled = implausible(epochs[signal_column], max_signal_value)
    if nulled.any():
        epochs = epochs.copy()
        epochs.loc[nulled, signal_column] = np.nan
    # Positional, because `epochs` was just reset_index'd and every window's
    # slice below is taken from the same frame.
    implausible_at = pd.Series(nulled, index=epochs.index)
    # What `_window_rows` searches for each window's rows: the timestamps ahead
    # of the NaT rows, which `sort_values` put last and no window holds.
    dated_timestamps = epochs["timestamp"].iloc[: int(epochs["timestamp"].notna().sum())]

    # The bound, computed once. `segments.py` is the single authority on where a
    # recording breaks -- this module places windows and never decides that.
    # Single-subject, so the frame is a handful of rows. Each block carries its
    # own complete-day range, which is what the clip below is applied to.
    block_bounds = _coverage_bounds(
        epochs,
        epoch_length_s=epoch_length_s,
        max_gap_days=max_gap_days,
        respect_sessions=respect_sessions,
        deployment_regime=deployment_regime,
    )

    # The recording-level range still defines the hourly matrix the windows
    # index into. Every block's complete-day range lies inside it -- the first
    # block's clip starts where this does and the last block's ends where this
    # does -- so a window placed below is always a valid slice of it.
    first_midnight, last_midnight, dates = complete_day_range(epochs, epoch_length_s)
    n_complete_days = len(dates)
    if n_complete_days < length:
        return empty_features, empty_qc

    hourly = hourly_summary(
        epochs, dates, signal_column, min_wear_fraction_per_hour,
        wear_rule=hourly_wear_rule,
    )
    daily = daily_validity(hourly, min_valid_hours_per_day, epoch_length_s=epoch_length_s)
    daily_indexed = daily.set_index("date").reindex(dates)

    valid_day_arr = daily_indexed["is_valid_day"].fillna(False).to_numpy()
    n_valid_hours_per_day_arr = daily_indexed["n_valid_hours"].fillna(0).to_numpy().astype(int)

    # (n_complete_days, 24): per-hour masked_signal_mean, additionally NaN'd
    # out for whole invalid/missing days -- this is exactly compute_iv's
    # required raw_hourly contract (see nonparametric.py).
    raw_hourly_full = _build_full_matrix(hourly, dates)
    raw_hourly_full[~valid_day_arr] = np.nan

    # Cosinor's transform is applied ONCE, here, to the hourly matrix -- so
    # that the mean diurnal profile is derived from already-transformed
    # values. log(mean(x)) != mean(log(x)), and transforming after averaging
    # would make the profile- and series-based fits two views of *different*
    # data rather than the same data. NPAR and descriptive features keep the
    # untransformed matrix, matching GGIR (its `g.IVIS` receives the un-logged
    # `Xi`) -- see features/circadian/cosinor.py.
    cosinor_hourly_full = apply_transform(raw_hourly_full, cosinor_transform)

    # Per-date day length / DST-transition facts for the whole recording,
    # computed once and sliced per window below.
    day_calendar = timebase.build_day_calendar(dates, timezone)
    dst_day_arr = day_calendar["is_dst_transition_day"].to_numpy(dtype=bool)

    # Placed per block, the stride re-anchored at each block's first day, and
    # clipped to THAT block's complete-day range -- so every window here is one
    # `segments.enumerate_windows` would also enumerate, and a window crossing
    # a block or covering a partial day is never placed at all. Dropped, not
    # flagged: the feature row for such a window would carry a mean over hours
    # that do not exist, and a scalar has no room to say so -- unlike the DL
    # path's (values, mask) pair, where the same absence is representable and
    # is therefore kept. See the module docstring, "Placing versus bounding".
    placed = _place_windows(block_bounds, length=length, step_size=step_size)

    # Everything a window's row needs that does not change from window to
    # window, gathered once; `_window_row` is the per-window body.
    state = _SweepState(
        epochs=epochs,
        dated_timestamps=dated_timestamps,
        implausible_at=implausible_at,
        first_midnight=first_midnight,
        raw_hourly_full=raw_hourly_full,
        cosinor_hourly_full=cosinor_hourly_full,
        valid_day_arr=valid_day_arr,
        n_valid_hours_per_day_arr=n_valid_hours_per_day_arr,
        dst_day_arr=dst_day_arr,
        participant_id=participant_id,
        source=source,
        signal_column=signal_column,
        length=length,
        step_size=step_size,
        descriptive_gate=descriptive_gate,
        circadian_applicable=circadian_applicable,
        min_wear_fraction_per_hour=min_wear_fraction_per_hour,
        min_valid_hours_per_day=min_valid_hours_per_day,
        min_valid_days_per_window=min_valid_days_per_window,
        min_populated_profile_bins=min_populated_profile_bins,
        timezone=timezone,
        cosinor_transform=cosinor_transform,
    )
    feature_rows = []
    qc_rows = []
    for window_start, window_end in placed:
        feature_row, qc_row = _window_row(state, window_start, window_end)
        feature_rows.append(feature_row)
        qc_rows.append(qc_row)

    if not feature_rows:
        return empty_features, empty_qc

    features_df = pd.DataFrame(feature_rows, columns=WINDOWED_FEATURE_COLUMNS).astype(WINDOWED_FEATURE_DTYPES)
    qc_df = pd.DataFrame(qc_rows, columns=WINDOW_QC_COLUMNS).astype(WINDOW_QC_DTYPES)
    return features_df, qc_df


class _BlockSpan(NamedTuple):
    """One coverage block, as :func:`_place_windows` sees it.

    ``first_date``/``exclusive_end`` are the block as ``segments.py`` reports
    it -- every recorded date, partial boundary days included -- and are what
    the stride is anchored on, so the classical grid stays a subset of the DL
    grid. ``clip_start``/``clip_end`` are the block's **own** complete-day
    range from ``tables/daily.complete_day_range``: the first midnight rounded
    up, the last rounded down. A window must lie inside both.

    ``session_id`` is the block's session as ``segments.find_coverage_blocks``
    reports it: ``<NA>`` where the rows record none, or where a block spans two
    sessions (only possible with ``respect_sessions=False``). The sweep never
    reads it; :func:`place_windows_from_coverage` puts it on each window.
    """

    first_date: pd.Timestamp
    exclusive_end: pd.Timestamp
    clip_start: pd.Timestamp
    clip_end: pd.Timestamp
    session_id: Any = None


def _coverage_bounds(
    epochs: pd.DataFrame,
    *,
    epoch_length_s: int,
    max_gap_days: int,
    respect_sessions: bool,
    deployment_regime: str | None = None,
) -> list[_BlockSpan]:
    """This subject's coverage blocks, each with its own complete-day range.

    The coverage table of the subject's epochs (``tables/coverage.py``), then
    :func:`_bounds_from_coverage` -- the same two steps
    :func:`place_windows_from_coverage` takes over a stored coverage table, so
    the sweep and every unit grid place windows by one definition.
    """
    rows = coverage_table.build_coverage_table(epochs, epoch_length_s)
    bounds = _bounds_from_coverage(
        rows,
        max_gap_days=max_gap_days,
        respect_sessions=respect_sessions,
        deployment_regime=deployment_regime,
    )
    return bounds[0][1] if bounds else []


def _bounds_from_coverage(
    rows: pd.DataFrame,
    *,
    max_gap_days: int,
    respect_sessions: bool,
    deployment_regime: str | None = None,
) -> list[tuple[str, list[_BlockSpan]]]:
    """Coverage blocks and their complete-day ranges, per participant, from coverage rows.

    A thin adapter over ``segments.py`` -- deliberately not a second
    implementation of run-finding. ``find_coverage_blocks`` reports ``last_date``
    inclusive, so the exclusive end is one day later, which is the form the
    containment test wants.

    The complete-day range is derived **per block, from that block's own rows**:
    its earliest ``first_epoch`` rounded up to midnight and its latest
    ``last_epoch_end`` rounded down, which is what
    ``tables/daily.complete_day_range`` computes from the block's epochs. Computed
    once over the whole recording, the clip would protect only the recording's
    two ends, while every session boundary and every gap in between starts and
    stops mid-day too. Where sessions define the blocks, a block's rows are
    selected by ``session_id`` as well: two deployments can share a calendar day,
    and each has its own row for it. The rows are assigned to their blocks in one
    pass (:func:`_block_extents`): a cohort can hold many blocks per
    participant, so an experiment's unit grid at cohort scale has hundreds of
    thousands.
    """
    blocks = segments.find_coverage_blocks(
        rows[[schema.PARTICIPANT_ID_COLUMN, schema.SESSION_COLUMN, "date"]],
        max_gap_days=max_gap_days,
        respect_sessions=respect_sessions,
        deployment_regime=deployment_regime,
    )
    one_day = pd.Timedelta(1, "D")
    first, last_end, held = _block_extents(rows, blocks, respect_sessions=respect_sessions)
    if first[held].isna().any() or last_end[held].isna().any():
        # A block whose every row lacks the epoch: NaT has no normalize(), which raises here as it always has.
        bad = int(np.flatnonzero(held & (first.isna() | last_end.isna()).to_numpy())[0])
        first.iloc[bad].normalize()
        last_end.iloc[bad].normalize()
    normal = first.dt.normalize()
    # The first midnight rounded up and the last rounded down: the block's own complete-day range.
    clip_start = normal + pd.to_timedelta((first != normal).to_numpy(dtype="int64"), unit="D")
    spans = [
        _BlockSpan(start, end, clip_from, clip_to, session_id=session) if keep else None
        for start, end, clip_from, clip_to, session, keep in zip(
            blocks["first_date"].tolist(), (blocks["last_date"] + one_day).tolist(), clip_start.tolist(),
            last_end.dt.normalize().tolist(), blocks[schema.SESSION_COLUMN].tolist(), held.tolist())
    ]
    # Participants in sorted order, each one's blocks in the frame's order: the order of
    # ``blocks.groupby(participant_id, sort=True)``, whose group numbers ``ngroup`` gives.
    number = blocks.groupby(schema.PARTICIPANT_ID_COLUMN, sort=True).ngroup().to_numpy(dtype="float64")
    numbered = np.flatnonzero(~np.isnan(number))
    order = numbered[np.argsort(number[numbered], kind="stable")]
    starts = np.flatnonzero(np.r_[True, np.diff(number[order]) != 0]) if len(order) else np.array([], int)
    people = blocks[schema.PARTICIPANT_ID_COLUMN].tolist()
    out: list[tuple[str, list[_BlockSpan]]] = []
    for begin, end in zip(starts, [*starts[1:], len(order)]):
        positions = order[begin:end]
        # A block holding no row is skipped (unreachable: a block is made of exactly these rows).
        out.append((str(people[positions[0]]), [spans[p] for p in positions if spans[p] is not None]))
    return out


def _block_extents(
    rows: pd.DataFrame, blocks: pd.DataFrame, *, respect_sessions: bool
) -> tuple[pd.Series, pd.Series, np.ndarray]:
    """Each block's earliest ``first_epoch`` and latest ``last_epoch_end`` over the coverage rows inside it.

    Aligned with ``blocks`` (``segments.find_coverage_blocks``'s frame) by
    position: ``(first, last_end, held)``, ``held`` false (and the extents
    ``NaT``) for a block holding no row.
    A row is inside a block when it is the block's participant's, its ``date``
    lies in ``[first_date, last_date]`` and, under ``respect_sessions``, its
    ``session_id`` is the block's -- ``<NA>`` matching ``<NA>``: one unnamed
    session, not "matches nothing", the reading ``find_coverage_blocks`` gave
    it when it drew the block.

    One pass over the table rather than one selection per block: within one
    participant (and one session, under ``respect_sessions``) blocks are
    disjoint runs of days, so the only block a row can be inside is the last
    one starting on or before its date -- found for every row at once by a
    sorted search over (group, date) keys -- and it is inside when its date is
    also on or before that block's ``last_date``. Dates are compared exactly
    (nanoseconds, ranked), and a row with no date lies in no block. Minimum and
    maximum skip ``NaT`` as ``Series.min``/``max`` do, so the extents are those
    of the rows a block-by-block selection picks. Built from flat arrays -- a
    few columns of the table at a time, freed as it goes -- rather than frames:
    planning a task over many participants holds the coverage table already.
    """
    n_rows, n_blocks = len(rows), len(blocks)
    if n_blocks == 0 or n_rows == 0:
        empty = pd.Series(pd.NaT, index=pd.RangeIndex(n_blocks), dtype="datetime64[ns]")
        return empty, empty.copy(), np.zeros(n_blocks, dtype=bool)
    # Each row's and each block's group -- the participant and, under respect_sessions, the session -- as codes
    # over the rows' own values. A <NA> session is coded -1 on both sides: one unnamed session.
    people, known = pd.factorize(rows[schema.PARTICIPANT_ID_COLUMN].astype("string"))
    group = people.astype(np.int64)
    block_group = pd.Index(known).get_indexer(blocks[schema.PARTICIPANT_ID_COLUMN].astype("string")).astype(np.int64)
    del people
    if respect_sessions:
        sessions, named = pd.factorize(rows[schema.SESSION_COLUMN].astype("string"))
        block_sessions = pd.Index(named).get_indexer(blocks[schema.SESSION_COLUMN].astype("string"))
        width = len(named) + 1
        group = group * width + (sessions.astype(np.int64) + 1)
        block_group = block_group * width + (block_sessions.astype(np.int64) + 1)
        del sessions
    # One key per row and per block: its group's dense code, then its date's rank among every date (exact order).
    _, code = np.unique(np.concatenate([group, block_group]), return_inverse=True)
    del group
    row_code, block_code = code[:n_rows], code[n_rows:]
    day = rows["date"].to_numpy(dtype="datetime64[ns]")
    undated = np.isnat(day)
    day = day.view(np.int64)
    first_day = blocks["first_date"].to_numpy(dtype="datetime64[ns]").view(np.int64)
    last_day = blocks["last_date"].to_numpy(dtype="datetime64[ns]").view(np.int64)
    values, rank = np.unique(np.concatenate([day, first_day]), return_inverse=True)
    width = len(values)
    del values
    key = row_code * width + rank[:n_rows]
    block_key = block_code * width + rank[n_rows:]
    del rank, code
    # The last block of the row's group starting on or before its date, if any.
    order = np.argsort(block_key, kind="stable")
    position = np.searchsorted(block_key[order], key, side="right") - 1
    del key
    candidate = order[np.maximum(position, 0)]
    inside = (position >= 0) & (block_code[candidate] == row_code) & (day <= last_day[candidate]) & ~undated
    del position, day, undated
    where = np.flatnonzero(inside)
    block = candidate[where]
    del candidate, inside
    every = pd.RangeIndex(n_blocks)
    first = pd.Series(rows["first_epoch"].to_numpy()[where]).groupby(block).min().reindex(every)
    last_end = pd.Series(rows["last_epoch_end"].to_numpy()[where]).groupby(block).max().reindex(every)
    held = np.zeros(n_blocks, dtype=bool)
    held[block] = True
    return first, last_end, held


def _place_windows(
    block_bounds: list[_BlockSpan],
    *,
    length: int,
    step_size: int,
) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Every ``[window_start, window_end)`` the sweep will compute, in order.

    The stride is anchored at **each block's own first day** and restarts at
    the next block -- the same arithmetic as ``segments.enumerate_windows``
    (``window_start = first_date + k * step_size``), so the two halves of
    ``windowing/`` place windows identically for every ``step_size``, not only
    for ``1``. Anchoring once at the recording's first midnight and striding
    over blocks would, at ``step_size > 1``, skip up to ``step_size - 1`` days
    at the head of every block after a break, and the DL path would not.

    A window is kept only when it lies wholly inside one block *and* inside
    that block's ``[clip_start, clip_end)``: the first condition is bounding,
    the second is this path's own rule that a partially recorded boundary day
    is discarded (``tables/daily.complete_day_range``), which coverage blocks
    deliberately do not share. So at either end
    of any block a window the DL path would place on a partial day is absent
    here, and every window that *is* here is one the DL path also enumerates
    -- the classical grid is a subset of the DL grid. See
    :func:`_coverage_bounds`.
    """
    placed: list[tuple[pd.Timestamp, pd.Timestamp]] = []
    span = pd.Timedelta(length, "D")
    stride = pd.Timedelta(step_size, "D")
    for block in block_bounds:
        window_start = block.first_date
        while window_start + span <= block.exclusive_end:
            window_end = window_start + span
            if block.clip_start <= window_start and window_end <= block.clip_end:
                placed.append((window_start, window_end))
            window_start += stride
    return placed


def place_windows(
    epochs: pd.DataFrame,
    *,
    epoch_length_s: int,
    length: int,
    step_size: int,
    max_gap_days: int,
    respect_sessions: bool,
    deployment_regime: str | None = None,
) -> list[tuple[pd.Timestamp, pd.Timestamp]]:
    """Where :func:`sweep_windows` would place its windows for one participant, computing nothing.

    The same two steps the sweep takes -- coverage blocks for ``max_gap_days``,
    then windows clipped to each block's complete days -- so a count of these
    is exactly the number of rows the sweep writes for this person. For
    showing what a gap budget does before a sweep is run.

    Parameters
    ----------
    epochs : pandas.DataFrame
        One participant's canonical epochs (``timestamp``, and ``session_id``
        where sessions bound blocks).
    epoch_length_s, length, step_size, max_gap_days, respect_sessions, deployment_regime
        As for :func:`sweep_windows`. ``max_gap_days`` has no default there
        and none here.

    Returns
    -------
    list of (window_start, window_end)
    """
    if epochs.empty:
        return []
    bounds = _coverage_bounds(
        epochs,
        epoch_length_s=epoch_length_s,
        max_gap_days=max_gap_days,
        respect_sessions=respect_sessions,
        deployment_regime=deployment_regime,
    )
    return _place_windows(bounds, length=length, step_size=step_size)


#: Columns of :func:`place_windows_from_coverage`'s result, in order. ``session_id``
#: is the session of the block the window lies in (a window never spans two
#: blocks), ``<NA>`` where the coverage rows record none; it is never part of a key.
PLACED_WINDOW_COLUMNS: list[str] = [
    schema.PARTICIPANT_ID_COLUMN, schema.SESSION_COLUMN, "window_start", "window_end"]


def place_windows_from_coverage(
    coverage: pd.DataFrame,
    *,
    length: int,
    step_size: int,
    max_gap_days: int,
    respect_sessions: bool,
    deployment_regime: str | None = None,
) -> pd.DataFrame:
    """Every window the classical sweep places, for every participant of a coverage table.

    The unit grid, computed without reading ``epochs`` or any feature: coverage
    blocks for ``max_gap_days``, the stride restarting at each block's first day,
    and windows clipped to each block's complete days -- exactly what
    :func:`sweep_windows` places, since both go through the same block bounds.
    Any ``length`` works, including one below the circadian minimum.

    Parameters
    ----------
    coverage : pandas.DataFrame
        A canonical coverage table (``schema.COVERAGE_COLUMNS``), any number of
        participants, one resolution (refused otherwise).
    length, step_size, max_gap_days, respect_sessions, deployment_regime
        As for :func:`sweep_windows`, in whole calendar days. No defaults.

    Returns
    -------
    pandas.DataFrame
        :data:`PLACED_WINDOW_COLUMNS`, half-open ``[window_start, window_end)`` at
        midnight, sorted by participant then start, each window with its block's
        ``session_id`` (``<NA>`` where the coverage rows record none, or where a
        block spans two sessions under ``respect_sessions=False``). Empty (typed)
        when nothing fits.
    """
    if length < 1 or not 0 < step_size <= length:
        raise ValueError(f"need length >= 1 and 0 < step_size <= length, got length={length}, step_size={step_size}")
    if not coverage.empty and coverage["epoch_length_s"].nunique() > 1:
        # Two resolutions' rows would merge their blocks and clips into windows
        # neither resolution places: one table per resolution, as epochs.
        raise ValueError(
            f"coverage holds epoch lengths {sorted(int(x) for x in coverage['epoch_length_s'].unique())}: "
            "one resolution per call"
        )
    records = []
    if not coverage.empty:
        for person, spans in _bounds_from_coverage(
            coverage,
            max_gap_days=max_gap_days,
            respect_sessions=respect_sessions,
            deployment_regime=deployment_regime,
        ):
            # One block at a time: the stride restarts at each block anyway, so
            # this is the same placement, and each window learns its block's session.
            for span in spans:
                session = None if pd.isna(span.session_id) else str(span.session_id)
                records.extend((person, session, start, end)
                               for start, end in _place_windows([span], length=length, step_size=step_size))
    frame = pd.DataFrame(records, columns=PLACED_WINDOW_COLUMNS)
    return frame.astype(
        {schema.PARTICIPANT_ID_COLUMN: schema.ID_DTYPE, schema.SESSION_COLUMN: schema.ID_DTYPE,
         "window_start": "datetime64[ns]", "window_end": "datetime64[ns]"}
    )


#: Columns of :func:`block_whole_days`' result, in order.
BLOCK_WHOLE_DAYS_COLUMNS: list[str] = [
    schema.PARTICIPANT_ID_COLUMN, schema.SESSION_COLUMN, "whole_days"]


def block_whole_days(
    coverage: pd.DataFrame,
    *,
    max_gap_days: int,
    respect_sessions: bool,
    deployment_regime: str | None = None,
) -> pd.DataFrame:
    """The whole days of every coverage block: the longest window the classical sweep can place in it.

    A window lies inside one block's complete-day range (:func:`place_windows_from_coverage`),
    so a block of ``n`` whole days holds windows of up to ``n`` days, and one of
    none (a single partial day, say) holds no window at all. Read from the same
    block bounds the sweep places windows by, so the two never disagree.

    Parameters
    ----------
    coverage : pandas.DataFrame
        A canonical coverage table, one resolution.
    max_gap_days, respect_sessions, deployment_regime
        As for :func:`sweep_windows`. No defaults.

    Returns
    -------
    pandas.DataFrame
        :data:`BLOCK_WHOLE_DAYS_COLUMNS`, one row per block, participants in
        sorted order; ``whole_days`` counts the calendar days recorded from
        midnight to midnight, bridged empty days included.
    """
    records = []
    if not coverage.empty:
        for person, spans in _bounds_from_coverage(
            coverage,
            max_gap_days=max_gap_days,
            respect_sessions=respect_sessions,
            deployment_regime=deployment_regime,
        ):
            for span in spans:
                session = None if pd.isna(span.session_id) else str(span.session_id)
                records.append((person, session, max(0, (span.clip_end - span.clip_start).days)))
    frame = pd.DataFrame(records, columns=BLOCK_WHOLE_DAYS_COLUMNS)
    return frame.astype(
        {schema.PARTICIPANT_ID_COLUMN: schema.ID_DTYPE, schema.SESSION_COLUMN: schema.ID_DTYPE,
         "whole_days": "int64"}
    )


@dataclass(frozen=True, eq=False)
class _SweepState:
    """What every window of one sweep shares: the recording's matrices and the
    parameters that decide a row. Built once by :func:`sweep_windows`, read by
    :func:`_window_row`. ``eq=False`` because several of the fields are arrays.

    ``epochs`` is sorted by timestamp with a fresh index, and
    ``dated_timestamps`` is its ``timestamp`` column without the NaT rows that
    sorting put last, so a position found in it is a position in ``epochs``.
    """

    epochs: pd.DataFrame
    dated_timestamps: pd.Series
    implausible_at: pd.Series
    first_midnight: pd.Timestamp
    raw_hourly_full: np.ndarray
    cosinor_hourly_full: np.ndarray
    valid_day_arr: np.ndarray
    n_valid_hours_per_day_arr: np.ndarray
    dst_day_arr: np.ndarray
    participant_id: str
    source: str
    signal_column: str
    length: int
    step_size: int
    descriptive_gate: str
    circadian_applicable: bool
    min_wear_fraction_per_hour: float
    min_valid_hours_per_day: int
    min_valid_days_per_window: int
    min_populated_profile_bins: int
    timezone: str | None
    cosinor_transform: str


def _window_row(
    state: _SweepState, window_start: pd.Timestamp, window_end: pd.Timestamp
) -> tuple[dict, dict]:
    """One window's feature row and QC row.

    The per-window body of :func:`sweep_windows`, split out so the sweep reads as *place, then compute per window*
    rather than as one 300-line function. Nothing about the arithmetic changed:
    every local store re-swept frame-identical across the split.
    """
    s = state
    start_idx = (window_start - s.first_midnight).days
    end_idx = start_idx + s.length

    window_raw_hourly = s.raw_hourly_full[start_idx:end_idx]
    window_cosinor_hourly = s.cosinor_hourly_full[start_idx:end_idx]
    window_valid_days = s.valid_day_arr[start_idx:end_idx]
    n_dst_transition_days = int(s.dst_day_arr[start_idx:end_idx].sum())
    dst_affected = bool(n_dst_transition_days > 0)
    n_hours_total = s.length * 24
    n_valid_hours = int(s.n_valid_hours_per_day_arr[start_idx:end_idx].sum())
    n_valid_days = int(window_valid_days.sum())
    valid_hours_fraction = n_valid_hours / n_hours_total

    # The profile is built before the QC decision, not after: how many
    # hour-of-day bins it actually populates is itself one of the QC
    # criteria (a bin is empty only when that hour was invalid on every
    # valid day in the window -- a charging routine, a shower slot, a
    # consistent work rule). Deciding qc_pass without it is what let a
    # qc_pass=True window ship an all-NaN circadian row.
    hourly_profile = _mean_hourly_profile(window_raw_hourly)
    n_populated_profile_bins = int(np.count_nonzero(~np.isnan(hourly_profile)))
    cosinor_profile = _mean_hourly_profile(window_cosinor_hourly)

    # Two kinds of failure, deliberately distinguished (see schema.py):
    # the first two mean the estimate is not computable, so the circadian
    # columns are NaN'd; DST means it IS computable but the window's local
    # clock is non-standard, so its values are kept for inspection and
    # only qc_pass says to keep them out of primary analysis.
    if not s.circadian_applicable:
        # Structural, not measured: no window of this length can reach the
        # valid-day threshold, so the two measured reasons below describe
        # checks that were never meaningfully run. One truthful reason,
        # not three -- and `n_valid_days`/`n_populated_profile_bins` are
        # still reported on the row as the measurements they are.
        blocking_reasons = [QC_REASON_CIRCADIAN_NOT_APPLICABLE]
    else:
        blocking_reasons = []
        if n_valid_days < s.min_valid_days_per_window:
            blocking_reasons.append(QC_REASON_INSUFFICIENT_VALID_DAYS)
        if n_populated_profile_bins < s.min_populated_profile_bins:
            blocking_reasons.append(QC_REASON_INSUFFICIENT_PROFILE_BINS)

    circadian_computable = not blocking_reasons
    qc_fail_reasons = list(blocking_reasons)
    if dst_affected:
        qc_fail_reasons.append(QC_REASON_DST_TRANSITION)
    qc_pass = not qc_fail_reasons

    rows = _window_rows(s, window_start, window_end)
    # A view of `s.epochs`: nothing below writes to it.
    window_epochs = s.epochs.iloc[rows]
    # Both branches state the <NA> handling explicitly rather than leaving it
    # to pandas' boolean indexing, which has changed between versions over
    # whether <NA> in a mask raises or silently reads as False.
    # `.astype("boolean")` before either fillna: on a column that reached
    # here as object dtype, pandas downcasts on fillna and warns, and the
    # three-state semantics are only well defined on the nullable dtype
    # anyway. `tables/daily._effective_wear` does the same for the same
    # reason.
    window_wear = window_epochs["wear_flag"].astype("boolean")
    window_values = window_epochs[s.signal_column]
    if s.descriptive_gate == "worn":
        gate = window_wear.fillna(False)
    else:  # "observed" -- validated by the caller, so no third branch is reachable
        # `fillna(True)` is "not positively reported as non-wear", NOT
        # "assume worn": a measured False still excludes. Paired with
        # notna() so an epoch with nothing to average never contributes.
        gate = window_values.notna() & window_wear.fillna(True)
    descriptive = descriptive_stats(window_values.loc[gate].to_numpy())
    n_epochs_implausible = int(s.implausible_at.iloc[rows].sum())

    circadian = (
        _extract_circadian_features(
            hourly_profile,
            window_raw_hourly,
            cosinor_profile=cosinor_profile,
            cosinor_hourly=window_cosinor_hourly,
        )
        if circadian_computable
        else dict(_NAN_CIRCADIAN_FEATURES)
    )

    # An analysis window is a slice of time, so it can straddle two
    # deployments; <NA> then says so rather than naming one of them. Unlike
    # the canonical producers this frame is built with
    # pd.DataFrame(rows, columns=...), which would emit an all-null column
    # silently if this were forgotten -- hence the test that pins it.
    window_session_id = single_or_none(window_epochs[schema.SESSION_COLUMN])

    feature_row = {
        "participant_id": s.participant_id,
        "session_id": window_session_id,
        "window_start": window_start,
        "window_end": window_end,
        "coverage_fraction": valid_hours_fraction,
        "source": s.source,
        "cosinor_transform": s.cosinor_transform,
        **circadian,
        **descriptive,
    }
    qc_row = {
        "participant_id": s.participant_id,
        "session_id": window_session_id,
        "window_start": window_start,
        "window_end": window_end,
        "length_days": s.length,
        "step_size_days": s.step_size,
        "min_wear_fraction_per_hour": s.min_wear_fraction_per_hour,
        "min_valid_hours_per_day": s.min_valid_hours_per_day,
        "min_valid_days_per_window": s.min_valid_days_per_window,
        "min_populated_profile_bins": s.min_populated_profile_bins,
        "n_hours_total": n_hours_total,
        "n_valid_hours": n_valid_hours,
        "valid_hours_fraction": valid_hours_fraction,
        "n_days_total": s.length,
        "n_valid_days": n_valid_days,
        "n_populated_profile_bins": n_populated_profile_bins,
        "n_epochs_implausible": n_epochs_implausible,
        "timezone": s.timezone,
        "n_dst_transition_days": n_dst_transition_days,
        "dst_affected": dst_affected,
        "qc_pass": qc_pass,
        "qc_fail_reasons": ",".join(qc_fail_reasons),
        "source": s.source,
    }
    return feature_row, qc_row


def _window_rows(state: _SweepState, window_start: pd.Timestamp, window_end: pd.Timestamp) -> slice:
    """The positions in ``state.epochs`` of the rows with ``window_start <= timestamp < window_end``.

    Two binary searches in ``state.dated_timestamps``, so a window costs the
    same however long the recording is. The rows are those the comparison
    ``(timestamp >= window_start) & (timestamp < window_end)`` selects, in the
    same order, because ``state.epochs`` is sorted by timestamp and its NaT rows,
    which no comparison selects, come after every dated one.
    """
    return slice(
        int(state.dated_timestamps.searchsorted(window_start, side="left")),
        int(state.dated_timestamps.searchsorted(window_end, side="left")),
    )


def _build_full_matrix(hourly: pd.DataFrame, dates: pd.DatetimeIndex) -> np.ndarray:
    """``(len(dates), 24)`` matrix of per-hour ``masked_signal_mean``.

    Does not yet zero out whole invalid days -- the caller ANDs in
    day-level validity (see ``sweep_windows``), since day validity needs
    to be computed once regardless and this keeps this function a pure
    reshape.
    """
    if len(dates) == 0:
        return np.empty((0, 24))

    pivot = hourly.pivot(index="date", columns="hour", values="masked_signal_mean")
    pivot = pivot.reindex(index=dates, columns=range(24))
    return pivot.to_numpy(dtype=float, copy=True)


def _mean_hourly_profile(raw_hourly: np.ndarray) -> np.ndarray:
    """24-bin mean diurnal profile of a window's ``(n_days, 24)`` matrix.

    An hour-of-day column that is NaN on every day of the window stays NaN
    here (numpy warns on an all-NaN slice; that is the expected, meaningful
    case, so the warning is suppressed rather than the value defended
    against).
    """
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)
        return np.nanmean(raw_hourly, axis=0)


def _extract_circadian_features(
    hourly_profile: np.ndarray,
    raw_hourly: np.ndarray,
    *,
    cosinor_profile: np.ndarray,
    cosinor_hourly: np.ndarray,
) -> dict[str, float]:
    """Cosinor (both variants) + NPAR features for one computable window.

    Takes **two** views of the same window: the untransformed
    ``hourly_profile``/``raw_hourly`` pair, which feeds NPAR (L5 and M10 are in
    the signal's own unit, IS, IV and RA have none and do not change with its
    scale; GGIR too hands ``g.IVIS`` its un-logged series), and
    the ``cosinor_profile``/``cosinor_hourly`` pair, transformed once by the
    caller. Passing both rather than transforming here keeps the transform a
    single, auditable step -- and keeps the profile derived *from* transformed
    values rather than transformed *after* averaging.

    Parameters
    ----------
    hourly_profile : numpy.ndarray, shape (24,)
        Untransformed mean diurnal profile, from :func:`_mean_hourly_profile`.
    raw_hourly : numpy.ndarray, shape (n_days, 24)
        Untransformed window matrix, satisfying ``nonparametric.py``'s
        ``raw_hourly`` contract (one row per calendar day, invalid/missing
        days as an all-NaN row).
    cosinor_profile : numpy.ndarray, shape (24,)
        Mean diurnal profile of ``cosinor_hourly``.
    cosinor_hourly : numpy.ndarray, shape (n_days, 24)
        ``raw_hourly`` after ``cosinor.apply_transform``.

    Returns
    -------
    dict[str, float]
        The circadian columns of ``schema.py``'s windowed feature table.
        Each underlying estimator can independently return ``None`` on a
        degenerate signal (e.g. a genuinely flat window) even though the
        window cleared the caller's QC gate -- each such ``None`` maps to
        ``NaN`` for just that group of columns, not the whole result. All
        of them tolerate missing profile bins; how many may be missing is
        the caller's ``min_populated_profile_bins`` gate.
    """
    result = dict(_NAN_CIRCADIAN_FEATURES)

    profile_fit = fit_cosinor_profile(cosinor_profile)
    if profile_fit is not None:
        result["cosinor_profile_mesor"] = profile_fit.mesor
        result["cosinor_profile_amplitude"] = profile_fit.amplitude
        result["cosinor_profile_acrophase_h"] = profile_fit.acrophase
        result["cosinor_profile_r2"] = profile_fit.r2

    series_fit = fit_cosinor_series(cosinor_hourly)
    if series_fit is not None:
        result["cosinor_series_mesor"] = series_fit.mesor
        result["cosinor_series_amplitude"] = series_fit.amplitude
        result["cosinor_series_acrophase_h"] = series_fit.acrophase
        result["cosinor_series_r2"] = series_fit.r2

    l5_m10 = compute_l5_m10(hourly_profile)
    if l5_m10 is not None:
        result["L5"] = l5_m10.l5
        result["L5_onset"] = l5_m10.l5_onset
        result["M10"] = l5_m10.m10
        result["M10_onset"] = l5_m10.m10_onset

        ra = ra_from_l5_m10(l5_m10)
        if ra is not None:
            result["RA"] = ra

    iv = compute_iv(raw_hourly)
    if iv is not None:
        result["IV"] = iv

    is_value = compute_is(hourly_profile, raw_hourly)
    if is_value is not None:
        result["IS"] = is_value

    return result
