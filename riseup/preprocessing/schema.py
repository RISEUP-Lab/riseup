"""Canonical and derived table schemas, plus the conformance gates.

Single source of truth for column names and types across the whole
``riseup/preprocessing`` pipeline. Its consumers -- the adapters, the stores in
``io/``, ``windowing/`` and the DL reader -- import names from here rather than
redefining them.

**Four CANONICAL tables** -- *the representation of the data*, one truth per
dataset, nothing in them depending on an analysis choice -- and **two
DERIVED tables**, which are analysis products, many per dataset, one set per
window configuration. The criterion deciding which tier a feature belongs to
is its natural support: a physiological or calendar unit (an epoch, a night,
a day) is canonical; an analysis window the user chose is derived.

Every adapter's output must pass the matching gate below::

    assert_canonical_epochs(df)
    assert_canonical_coverage(df)     # built by the store from epochs, never by an adapter
    assert_canonical_intervals(df)
    assert_canonical_daily(df)
    assert_canonical_participants(df)

Seven tables in all (the four canonical, the supplied participants table and
the two derived), draft but not frozen -- extend with new columns as needed, but
treat renaming or removing an existing column as a schema change, agreed with
every consumer of the tables before it lands, like any cohort or feature
definition change:

- Epoch-level table -- output of ``epoching.py``; consumed by
  ``windowing/classical.py`` and fed directly to DL pipelines.
- Coverage table -- which days hold data, one row per session-day, built
  from the epoch table by ``tables/coverage.py`` and written by the store
  beside it; every unit grid is computed from it.
- Sleep-episode table (the ``intervals`` table, currently with one
  hard-coded interval type) -- output of
  ``sensors/accelerometer/sleep_episodes.py``; one row per person per night,
  from either the raw-signal path or the vendor path. For the research-grade path,
  ``TST``/``WASO``/``sleep_latency``/``sleep_efficiency`` are skdh's own
  per-night endpoint metrics (``skdh.sleep.sleep.Sleep``'s default
  endpoints, computed during ``sleep_window.py``'s HDCZA/Cole-Kripke run),
  read straight off ``sleep_window.py``'s ``nightly`` output with no
  recomputation -- per the project's "wrap skdh, don't reinvent and
  separately validate" direction. The ``*_epoch`` columns are a parallel diagnostic:
  ``staging.py``'s wear-flag-aware epoch-level ``sleep_stage``, aggregated
  independently -- kept around because it surfaces real non-wear inside a
  TSO window that skdh's own endpoints (computed purely from the
  Cole-Kripke minute array, oblivious to our epoch-level ``wear_flag``)
  don't account for; see ``sensors/accelerometer/sleep_episodes.py``.
  The seven ``prv_*`` columns are the one thing on this table
  that is neither skdh's nor the vendor's: nocturnal **pulse**-rate
  variability, computed by ``sensors/bvp/prv.py`` over the detected sleep
  episode and merely carried through the aggregation. Null wherever the
  source has no raw pulse wave: of today's devices, all but the Empatica E4
  and EmbracePlus.
- Daily table -- one row per ``(participant_id, date)``: vendor daily summaries,
  daily step totals, wear time, resting HR, and per-day validity. The
  validity columns are what :func:`tables.daily.compute_daily_validity`
  computes, and ``windowing/classical.py`` imports it rather than recomputing,
  so validity has one definition. Having the table makes them a lookup and
  makes adherence independently inspectable.
- Participants table -- **long**, keyed on ``participant_id`` plus whichever of
  ``session_id`` and ``timestamp`` the study supplied (:func:`participants_key`).
  A person's clinical status changes over time (that is the premise of
  the platform's primary task), so a wide table cannot express "this participant was
  in an episode from March to June"; a cohort carrying only fixed demographics
  writes one row per participant, the degenerate long case. This is the label
  source ``labeling.py`` joins onto canonical and derived rows. **Supplied by
  the dataset owner, not produced by this package** -- ``tables/participants.py``
  reads and validates it. Only the key is canonical; the clinical/demographic
  payload is declared per dataset, since cohort and feature
  definitions are not this module's to invent.
- Windowed classical-feature table -- output of ``windowing/classical.py``;
  one row per person per window, with cosinor/NPAR/descriptive columns.
  Cosinor is shipped as **two variants of the same model on the same data**
  -- ``cosinor_profile_*`` (fitted to the window's 24-bin mean diurnal
  profile) and ``cosinor_series_*`` (fitted to the full sequential hourly
  series, GGIR's own formulation) -- plus ``cosinor_transform`` recording
  which input transform produced them. See ``windowing/features/circadian/cosinor.py``.
- Window QC table -- also output of ``windowing/classical.py``, one row per
  person per window (same ``(participant_id, window_start, window_end)`` key as
  the windowed classical-feature table above), reporting the QC parameters
  used, the measured valid-hour/valid-day counts, the local-clock/DST facts
  for the window (``timezone``, ``n_dst_transition_days``, ``dst_affected``
  -- see ``timebase.py``), and the pass/fail decision plus the named reasons
  behind it (``qc_pass``, ``qc_fail_reasons``). See ``windowing/classical.py``
  for the QC design and rationale.

**``entropy`` is not shipped** in the windowed classical-feature
table. ``skdh``'s ``SignalEntropy`` standardises its input (making the
feature scale-invariant -- it carries no activity-level information) and
sizes its histogram as ``ceil(sqrt(N))`` with an ``N``-dependent bias
correction, so its value is a function of how many worn epochs a window
happens to contain. Since a window's worn-epoch count is wear adherence,
that put an adherence channel inside a behavioural feature -- unacceptable
for a study whose primary contrast is a clinical group against controls,
where adherence plausibly differs by group. Still computable on request via
``features/descriptive.descriptive_stats(..., include_entropy=True)``, which
documents the redesign paths; not shipped in any canonical table.

**Identity.** The participant key is ``participant_id``
and it is a ``string``. One
name spans the study's own supplied ``participants`` file and the three
tables this package produces, so there is nothing left to map between them, and
a string is what cohorts actually supply -- ``sub-001``, ``ABC_012``,
``0000-ZZZ_000``. AoU's own CDR column keeps the name ``person_id`` inside
its pathway's materialisation step; that is a different table family,
and its adapter maps onto ``participant_id`` the way every adapter maps its
cohort's native identifier.

``session_id`` is on ``epochs``, ``intervals`` and ``daily``. It is **always present and nullable**: ``<NA>`` means the cohort has no
session concept, or -- on a row produced by an aggregation -- that the rows
reduced into it disagreed. It is descriptive provenance and is deliberately
**not** part of any uniqueness key; see :data:`SESSION_COLUMN`. A subject
recorded across several deployments still contributes to one ``epochs``, one
``intervals`` and one ``daily``.

Deliberately timestamp-native, not day-index-native -- integer day-indexing
(``day_idx``, anchored at 2010-01-01) is the legacy deep-learning loader's concern, kept
out of this canonical schema.

Represented as plain column-name lists + pandas-dtype-string dicts, not
``TypedDict``/``dataclass``/``pydantic`` -- ``pandas.DataFrame`` is the
working data structure throughout the pipeline, so a row-object model would
just be an extra layer to translate through.
``pd.DataFrame(..., columns=X_COLUMNS)`` / ``df.astype(X_DTYPES)`` consume
these directly.

``sleep_stage`` (epoch-level, accelerometer-pipeline-only) is nullable, typed as plain
``string``, and populated by ``staging.py``
as one of three values: ``"asleep"``, ``"awake_in_spt"`` (awake within a
night's detected sleep-opportunity/TSO window), or ``"wake"`` (everywhere
else, including an assumed whole night when no TSO was detected). Always
``null`` wherever ``wear_flag`` is ``False``.

**There is no ``tso_detected`` column.** It would be a
per-night fact denormalised onto every epoch of its day, read by nothing, and
non-nullable in a schema where the vendor path cannot populate it truthfully --
so ``epoching.py`` would have to write a placeholder ``False``, which is exactly the
"absence looks like data" failure this schema exists to prevent.

The fact lives where the night lives: **a night with a detected
sleep window has a row in the interval table, and a night without has none**.
Nights with no detected TSO are omitted entirely, never padded.
To recover the epoch-level view -- telling a real Cole-Kripke-derived ``"wake"``
apart from one merely assumed because no window was found that night -- join the
epoch's night onto the interval table and read presence or absence. Note the
attribution is not a plain calendar-date join: ``sleep_stage`` is assigned over
``skdh``'s own day windows (noon-to-noon by default), and ``night_date`` is the
date of the noon that opens the window a sleep period was found in, so an epoch
between midnight and noon belongs to the night dated the day before.
"""

import re
from collections.abc import Iterable

import pandas as pd

from riseup.preprocessing import rawsignal

# --- Identity ---------------------------------------------------------------
# One name for the participant across all four canonical tables AND the study's
# own supplied `participants` file.
# Every cohort this package will meet names its people with a string --
# ``sub-001``, ``ABC_012``, ``0000-ZZZ_000`` -- and AoU's numeric ids are a
# string's degenerate case, so the identifier is `string`, not `int64`. The
# *adapter* maps a cohort's native identifier onto this one; AoU's own CDR
# column stays `person_id` inside its pathway's materialisation step,
# which is a different table family entirely.

PARTICIPANT_ID_COLUMN: str = "participant_id"

#: The deployment marker, carried from the raw signal table onto every
#: canonical row. Re-exported rather than redeclared so the name has exactly
#: one definition (``rawsignal.py`` imports nothing, so this cannot cycle).
#:
#: **Descriptive provenance, not part of any uniqueness key.** ``epochs``
#: remains unique on ``(participant_id, timestamp)``: adding ``session_id`` to
#: the key would let two overlapping deployments of one person both write a row
#: at the same instant, which is exactly the corruption the gate exists to
#: catch and which ``sensors_extraction.py`` relies on it catching when it
#: concatenates per-session output.
SESSION_COLUMN: str = rawsignal.SESSION_COLUMN

#: Both identifiers are pandas' nullable ``string``. ``participant_id`` is
#: required on every row; ``session_id`` is nullable, and ``<NA>`` there means
#: "this cohort has no session concept", or -- after an aggregation -- "the
#: rows that were reduced into this one disagreed".
ID_DTYPE: str = "string"

#: What each state of ``epochs.wear_flag`` asserts. **Read this before using the
#: column as a mask.**
#:
#: ==========  ====================================================================
#: ``True``    Evidence the device was worn / the source reported enough signal.
#: ``False``   Evidence it was **not** -- a measurement was taken and failed.
#: ``<NA>``    **No evidence either way.** The source could not tell you.
#: ==========  ====================================================================
#:
#: **Why the third state exists.** In the All of Us cohort some participants
#: carry a tracker (Zip, One, Ultra, Flex,
#: Flex 2, Alta, Inspire, MobileTrack -- the bare names; the ``HR`` variants do
#: have sensors) with no optical heart-rate sensor at all, so the vendor path's
#: coverage measure is null for them by construction. Encoding that as ``False``
#: would record a hardware fact as a behavioural one -- every such participant
#: and their every epoch row indistinguishable from a device someone owned and
#: never put on. ``tables/epochs.wear_from_coverage`` refuses to guess: absence
#: of evidence is not evidence of either wear or non-wear.
#:
#: **The accelerometer path never emits ``<NA>``.** Raw signal always determines
#: wear, so the Axivity pathway and every future raw-sensor one produce exactly the two
#: states they always did; only the dtype string moved.
#:
#: **How to consume it.** ``mask = epochs["wear_flag"].fillna(False)`` is the
#: conservative reading and what every reducer in this package uses -- but say
#: it explicitly rather than relying on pandas' boolean-indexing default, which
#: has changed between versions. Treating ``<NA>`` as ``True`` is almost never
#: right. Excluding ``<NA>`` rows from a *denominator* is often right, and is
#: what ``tables/daily.py`` does -- see its lower-bound note.
WEAR_FLAG_STATES: dict[str, str] = {
    "True": "evidence of wear",
    "False": "evidence of non-wear",
    "<NA>": "no evidence either way -- the source could not determine it",
}

#: Identifiers land in filenames and path segments: ``io/canonical.qc_path``
#: builds ``wearables/qc/<participant_id>_qc_summary.json``, and the sharded
#: layout keys on them too. ``0000-ZZZ_000`` is safe; an id containing ``/``, a
#: space or a colon would silently produce a wrong path or an unwritable one.
#: Cheap to enforce at the gate, painful once a store exists.
ID_PATTERN: re.Pattern[str] = re.compile(r"^[A-Za-z0-9._-]+$")

# --- Epoch-level table (epoching.py output) ---------------------------------

EPOCH_COLUMNS: list[str] = [
    "participant_id",
    "session_id",
    "timestamp",
    "epoch_length_s",
    "enmo",
    "mad",
    "steps",
    "hr_avg",
    "temp_avg",
    "eda_scl_mean",
    "eda_valid_fraction",
    "eda_scr_count",
    "eda_scr_amplitude_sum",
    "bvp_quality_mean",
    "n_valid_minutes",
    "wear_flag",
    "sleep_stage",
    "source",
]

EPOCH_DTYPES: dict[str, str] = {
    "participant_id": ID_DTYPE,
    "session_id": ID_DTYPE,  # nullable; <NA> = no session concept, or sessions disagree
    "timestamp": "datetime64[ns]",  # epoch start, naive local time
    "epoch_length_s": "int64",
    "enmo": "float64",  # accelerometer pipeline only
    "mad": "float64",  # accelerometer pipeline only; raw-acc resolutions only, never aggregated
    "steps": "float64",  # vendor sources only
    # Vendor sources, OR derived from raw PPG by sensors/bvp/.
    # Both are a mean heart rate over the epoch and both belong here; which one
    # produced a given row is readable from `source`, exactly as for temp_avg.
    "hr_avg": "float64",
    # Near-body temperature, degC, mean over an epoch's in-bound samples.
    # ONE column for two physical quantities -- a wrist thermopile's SKIN
    # temperature (Empatica E4 and EmbracePlus) and a sensor package's own
    # DEVICE temperature (Axivity .cwa) -- told apart by `source` on the same
    # row, the way `wear_flag` is. Null wherever the device records none.
    # Interpretable as body-related ONLY where wear_flag is True: off the wrist
    # the same channel reads room air. See docs/developer/preprocessing/user-guide/data-contracts/canonical-tables.md.
    "temp_avg": "float64",
    # --- Electrodermal activity, from sensors/eda/ ---------------------------
    # Raw-EDA devices only (Empatica E4 and EmbracePlus); null everywhere else. All four
    # are written together or not at all, and a null means "this modality did
    # not cover this epoch", never zero.
    #
    # Mean of the epoch's VALID samples (Kleckner's four rules), microsiemens:
    # the skin conductance level. Taken from the signal as recorded, not from a
    # tonic component. Null below `min_eda_coverage` -- the same coverage rule
    # as temp_avg, for the same reason. This is the channel with
    # the free-living evidence behind it; the SCR pair below is more fragile.
    "eda_scl_mean": "float64",
    # Fraction of the epoch's EDA samples passing all four Kleckner 2018 rules
    # (range, slew, temperature-implies-not-worn, and 5 s around any of those).
    # A DATA-QUALITY and SKIN-CONTACT claim, deliberately NOT folded into
    # wear_flag, which stays on the accelerometer definition -- the two
    # legitimately disagree, because a band can be worn with a dry electrode
    # making no contact. See docs/developer/preprocessing/user-guide/data-contracts/canonical-tables.md.
    "eda_valid_fraction": "float64",
    # Skin conductance responses whose PEAK falls in this epoch, and the sum of
    # their amplitudes in microsiemens. The detection threshold is ABSOLUTE
    # (default 0.05 uS) and is recorded in the run's QC JSON: NeuroKit's own
    # `amplitude_min` is relative to the largest response in the array passed,
    # which couples the count to chunking many times over. The amplitude sum is
    # the more robust of the two.
    "eda_scr_count": "float64",
    "eda_scr_amplitude_sum": "float64",
    # --- Blood volume pulse, from sensors/bvp/ ------------------------------
    # Mean of NeuroKit's templatematch pulse-quality index over the epoch.
    # A WITHIN-SESSION RELATIVE index: each pulse is correlated against that
    # session's own average pulse shape, so it ranks epochs inside a recording
    # and does NOT compare across recordings or devices. Intended as a filter
    # on hr_avg, not as a feature. Deliberately a mean rather than a
    # fraction-above-threshold, so no cut-off is baked into a canonical table.
    "bvp_quality_mean": "float64",
    "n_valid_minutes": "Int64",  # nullable int; wherever available
    # NULLABLE, and the three states are not interchangeable:
    #   True  -- evidence of wear
    #   False -- evidence of NON-wear
    #   <NA>  -- the source could not tell you
    # See WEAR_FLAG_STATES below for why the third state had to exist.
    "wear_flag": "boolean",
    "sleep_stage": "string",  # nullable, accelerometer pipeline only; set by staging.py
    # There is no tso_detected column -- see the module
    # docstring. The interval table carries the fact by row presence.
    # e.g. 'icl_AX6'. AoU: 'aou_<model>' (one device model recorded), 'aou'
    # (device records disagree) or 'aou_unknown' (no device record) -- the
    # three states of provenance.compose_source.
    "source": "string",
}

# --- Sleep-episode table (sensors/accelerometer/sleep_episodes.py output) -------------------------

SLEEP_EPISODE_COLUMNS: list[str] = [
    "participant_id",
    "session_id",
    "night_date",
    "sleep_onset",
    "wake_time",
    "TST",
    "WASO",
    "sleep_efficiency",
    "sleep_latency",
    "midpoint",
    "coverage_fraction",
    "TST_epoch",
    "WASO_epoch",
    "sleep_latency_epoch",
    "sleep_efficiency_epoch",
    "night_qc_pass",
    "night_qc_flags",
    "source",
    "prv_rmssd_mean",
    "prv_rmssd_sd",
    "prv_sdnn_mean",
    "prv_sdnn_sd",
    "prv_n_windows_valid",
    "prv_n_windows_total",
    "prv_window_length_s",
]

SLEEP_EPISODE_DTYPES: dict[str, str] = {
    "participant_id": ID_DTYPE,
    "session_id": ID_DTYPE,
    "night_date": "datetime64[ns]",
    "sleep_onset": "datetime64[ns]",
    "wake_time": "datetime64[ns]",
    # accelerometer pipeline: skdh's own per-night endpoint metrics (sleep_window.py's
    # `nightly`), not recomputed here. Fitbit's own values,
    # vendor passthrough + QC only -- never
    # re-derived either.
    "TST": "float64",  # minutes
    # minutes. AoU: `minute_awake` (the additive reading).
    # On a *stages* night Fitbit imputes it.
    "WASO": "float64",
    # PERCENT, and the accelerometer path fills it from skdh as one. Fitbit's
    # `sleep_efficiency` is a *score*, not a percentage: it must not be passed
    # through into this column.
    "sleep_efficiency": "float64",
    # minutes. AoU CAN supply this -- `minute_to_fall_asleep` is cached in the
    # `sleep_summary` modality -- so it is no longer a vendor-path gap.
    "sleep_latency": "float64",
    "midpoint": "datetime64[ns]",
    # fraction of [sleep_onset, wake_time) with non-null sleep_stage
    # (accelerometer pipeline only; NaN for the All of Us adapter, which has no epoch-level
    # sleep_stage to measure coverage against).
    "coverage_fraction": "float64",
    # accelerometer-pipeline-only diagnostic columns: staging.py's wear-flag-aware
    # epoch-level sleep_stage, aggregated independently of skdh's own
    # endpoints above -- see sensors/accelerometer/sleep_episodes.py. NaN for the All of Us adapter.
    "TST_epoch": "float64",  # minutes
    "WASO_epoch": "float64",  # minutes
    "sleep_latency_epoch": "float64",  # minutes
    "sleep_efficiency_epoch": "float64",
    # Per-night plausibility QC (sensors/accelerometer/sleep_episodes.py), modelled on GGIR's
    # per-night `cleaningcode`: night_qc_pass is False whenever any check
    # fired, and night_qc_flags names which ones, comma-separated (empty
    # string when none did). Surfaces only -- no row is dropped and no
    # value is clamped. The bounds used are reported once per run rather
    # than per row (unlike WINDOW_QC_*), since a sleep-episode row is a
    # feature row and the flag string already names the bound that fired.
    "night_qc_pass": "bool",
    "night_qc_flags": "string",  # comma-separated codes; "" when none fired
    "source": "string",
    # --- Nocturnal pulse-rate variability, from sensors/bvp/prv.py ------------
    # Raw-PPG devices only (Empatica E4 and EmbracePlus); null everywhere else, including
    # on every vendor path -- Fitbit exposes no PPG waveform through the All of
    # Us CDR, so AoU emits all seven as null by construction.
    #
    # PRV, NOT HRV. These come from PPG pulse peaks, so they measure
    # *pulse*-rate variability. PRV tracks ECG heart-rate variability well at
    # rest and degrades with movement (Schaefer & Vagedes 2013), which is why
    # the measurement is confined to the detected sleep episode.
    #
    # WHAT THE VALUE IS: consecutive NON-OVERLAPPING windows of
    # `prv_window_length_s` are tiled across the night's sleep episode, the
    # index is computed per window, and the mean and sd ACROSS WINDOWS reach
    # the row. So `prv_rmssd_sd` is between-window dispersion within one night,
    # not a second variability index. A trailing remainder shorter than one
    # window is dropped.
    #
    # RMSSD is the load-bearing one -- the recommended time-domain index for
    # short recordings (Shaffer & Ginsberg 2017), most robust of the family to
    # artefact. SDNN over a 5-minute window is a short-term index and is NOT
    # comparable to the 24 h SDNN most of the clinical literature reports.
    "prv_rmssd_mean": "float64",  # ms
    "prv_rmssd_sd": "float64",  # ms, across windows
    "prv_sdnn_mean": "float64",  # ms
    "prv_sdnn_sd": "float64",  # ms, across windows
    # How many windows were tiled, and how many survived the artefact and
    # coverage rules. Carried so a consumer can tell a genuinely low PRV from a
    # night where almost no usable pulse was seen -- `prv_n_windows_valid == 0`
    # with null means is "not measured", never "no variability".
    "prv_n_windows_valid": "Int64",
    "prv_n_windows_total": "Int64",
    # PROVENANCE ON THE ROW, and it is here because of a
    # recorded mistake rather than on principle alone: the SCR detection
    # threshold has no per-row slot, so two stores built with different
    # thresholds are not comparable and only the QC JSON says so. RMSSD depends
    # on window length the same way -- a 5-minute and a 2-minute RMSSD are
    # different quantities sharing a name -- so the length that produced these
    # values travels with them.
    "prv_window_length_s": "Int64",  # seconds
}

# --- Windowed classical-feature table (windowing/classical.py output) -----------

WINDOWED_FEATURE_COLUMNS: list[str] = [
    "participant_id",
    "session_id",
    "window_start",
    "window_end",
    "coverage_fraction",
    "source",
    # cosinor (features/circadian/cosinor.py) -- two variants of the same
    # model on the same (optionally transformed) data; see that module and
    # windowing/classical.py for why both are shipped rather than one.
    #   profile_* : fitted to the window's 24-bin mean diurnal profile
    #   series_*  : fitted to the full sequential hourly series (GGIR's own
    #               formulation, via ActCR::ActCosinor)
    "cosinor_profile_mesor",
    "cosinor_profile_amplitude",
    "cosinor_profile_acrophase_h",
    "cosinor_profile_r2",
    "cosinor_series_mesor",
    "cosinor_series_amplitude",
    "cosinor_series_acrophase_h",
    "cosinor_series_r2",
    "cosinor_transform",
    # NPAR (features/circadian/nonparametric.py) -- steps-derived
    "IS",
    "IV",
    "L5",
    "L5_onset",
    "M10",
    "M10_onset",
    "RA",
    # descriptive (windowing/features/descriptive.py) -- generic
    "mean",
    "sd",
    "cv",
]

WINDOWED_FEATURE_DTYPES: dict[str, str] = {
    "participant_id": ID_DTYPE,
    "session_id": ID_DTYPE,
    "window_start": "datetime64[ns]",
    "window_end": "datetime64[ns]",
    "coverage_fraction": "float64",
    "source": "string",
    # --- cosinor, profile-based (fitted to the 24-bin mean diurnal profile).
    # MESOR/amplitude/acrophase are near-identical to the series-based pair
    # below (day-averaging is an exact reweighting of the same OLS problem on
    # balanced data, so they agree closely in practice). r2 is NOT:
    # between-day variance is removed before the fit, so it reports how
    # sinusoidal the AVERAGE DAY is, not variance explained in the data.
    # Report cosinor_series_r2, not this one. See cosinor.py.
    "cosinor_profile_mesor": "float64",
    "cosinor_profile_amplitude": "float64",
    "cosinor_profile_acrophase_h": "float64",  # decimal hours [0, 24); circular
    "cosinor_profile_r2": "float64",
    # --- cosinor, series-based (fitted to the full sequential hourly series).
    # GGIR's own formulation. cosinor_series_r2 is the reportable
    # goodness-of-fit: variance explained in the data as observed.
    "cosinor_series_mesor": "float64",
    "cosinor_series_amplitude": "float64",
    "cosinor_series_acrophase_h": "float64",  # decimal hours [0, 24); circular
    "cosinor_series_r2": "float64",
    # Which input transform produced the eight columns above -- 'log_mg_plus_1'
    # (GGIR's rule, ENMO), 'log1p' (counts such as steps) or 'raw'. Required with
    # no default, and bound to the column's unit by cosinor.TRANSFORM_SIGNALS.
    # Recorded per row because MESOR/amplitude are
    # NOT in acceleration units under the log transform and are not
    # back-transformable to g (E[log X] != log E[X]); a consumer that doesn't
    # know which transform ran cannot interpret them at all.
    "cosinor_transform": "string",
    "IS": "float64",
    "IV": "float64",
    "L5": "float64",
    "L5_onset": "float64",  # decimal hours [0, 24); circular
    "M10": "float64",
    "M10_onset": "float64",  # decimal hours [0, 24); circular
    "RA": "float64",
    "mean": "float64",
    "sd": "float64",
    "cv": "float64",
}

# --- Window QC table (windowing/classical.py output) -----------------------------

WINDOW_QC_COLUMNS: list[str] = [
    "participant_id",
    "session_id",
    "window_start",
    "window_end",
    "length_days",
    "step_size_days",
    "min_wear_fraction_per_hour",
    "min_valid_hours_per_day",
    "min_valid_days_per_window",
    "min_populated_profile_bins",
    "n_hours_total",
    "n_valid_hours",
    "valid_hours_fraction",
    "n_days_total",
    "n_valid_days",
    "n_populated_profile_bins",
    "n_epochs_implausible",
    "timezone",
    "n_dst_transition_days",
    "dst_affected",
    "qc_pass",
    "qc_fail_reasons",
    "source",
]

WINDOW_QC_DTYPES: dict[str, str] = {
    "participant_id": ID_DTYPE,
    "session_id": ID_DTYPE,
    "window_start": "datetime64[ns]",
    "window_end": "datetime64[ns]",
    "length_days": "int64",
    "step_size_days": "int64",
    # QC parameters used to produce this row -- recorded per row (not just
    # once) so a consumer can audit a qc_pass decision standalone, without
    # cross-referencing the code that produced it.
    "min_wear_fraction_per_hour": "float64",
    "min_valid_hours_per_day": "int64",
    "min_valid_days_per_window": "int64",
    "min_populated_profile_bins": "int64",
    "n_hours_total": "int64",  # always length_days * 24
    "n_valid_hours": "int64",
    "valid_hours_fraction": "float64",  # == WINDOWED_FEATURE table's coverage_fraction
    "n_days_total": "int64",  # always length_days; kept for standalone auditability
    "n_valid_days": "int64",
    # How many of the 24 hour-of-day bins in this window's mean diurnal
    # profile were populated. Without it, a qc_pass=True window whose
    # circadian columns are NaN is unexplainable from the QC table alone.
    "n_populated_profile_bins": "int64",
    # Epochs in this window whose `signal_column` value exceeded the sweep's
    # `max_signal_value` and was therefore NULLED before anything was computed.
    # Zero when nothing was bounded, and zero -- not null -- when
    # the sweep ran with no bound at all, since "no epoch exceeded a bound that
    # did not exist" is true. The bound itself is not on the row: it lives in
    # the feature store's `config.json`, because a threshold that decides which
    # VALUES exist partitions the store the way `max_gap_days` does.
    #
    # Why it must be recorded rather than silently cleaned: a mean computed
    # over a window one of whose epochs was discarded is a different quantity
    # from one where nothing was, and without this column the row cannot tell
    # a consumer which it is holding -- exactly the "absence must not look like
    # data" failure the package's design guards against. It is deliberately NOT
    # a qc_fail_reason: an artefact that was removed is not a window that
    # failed, and qc_pass keeps its exact meaning ("the circadian columns on
    # this row are usable").
    "n_epochs_implausible": "int64",
    # --- DST / local-clock validity (timebase.py) ---------------------------
    # The recording's IANA timezone, under the one-timezone-per-recording
    # assumption (timebase.py). Nullable: `null` means the source declared no
    # timezone, so the DST check could NOT be run -- distinct from running it
    # and finding nothing. When it is null, `dst_affected` is False because
    # nothing was checked, not because the window is known clean.
    "timezone": "string",
    # Local calendar days inside this window whose true length was not 24 h.
    "n_dst_transition_days": "int64",
    "dst_affected": "bool",
    # --- decision ------------------------------------------------------------
    # qc_pass is the AND of every criterion, including dst_affected.
    # qc_fail_reasons names the ones that fired, comma-separated (empty string
    # when none did) -- same shape as SLEEP_EPISODE's night_qc_flags.
    #
    # The two kinds of failure differ in what happens to the feature row, and
    # qc_fail_reasons is how a consumer tells them apart:
    #   INSUFFICIENT_VALID_DAYS / INSUFFICIENT_PROFILE_BINS -> the estimate is
    #       not computable; circadian columns are NaN.
    #   DST_TRANSITION -> the estimate IS computable but the window's local
    #       clock is non-standard; circadian columns stay POPULATED so the
    #       values remain inspectable, and qc_pass=False is the instruction to
    #       keep them out of primary circadian analysis.
    "qc_pass": "bool",
    "qc_fail_reasons": "string",
    "source": "string",
}


# --- Epoch resolutions ------------------------------------------------------
# Validated per FUNCTION, not per constant: a producer
# is strict about what it may emit, while the canonical table admits anything
# any legitimate producer can emit.

#: Resolutions the raw-accelerometer path may epoch to. Anything under 60 s is
#: too fine-grained for mental-health analysis, but MAD at 1-30 s stays legal
#: for experimentation. Validated by ``epoch_raw_signal()``.
ALLOWED_RAW_ACC_EPOCH_LENGTHS_S: tuple[int, ...] = (1, 5, 10, 15, 30, 60)

#: Resolutions ``aggregate_epochs()`` may target. Vendor intraday resolutions
#: are 1 s / 1 min / 5 min / 15 min -- i.e. 1, 60, 300, 900 -- *not* 5 s and
#: 15 s.
ALLOWED_EPOCH_LENGTHS_S: tuple[int, ...] = (60, 300, 900, 1800, 3600)

#: The union -- what ``assert_canonical_epochs()`` accepts. ``60`` is in both
#: lists deliberately: it is the only resolution at which the raw and vendor
#: paths are directly comparable.
ALLOWED_CANONICAL_EPOCH_LENGTHS_S: tuple[int, ...] = tuple(
    sorted(set(ALLOWED_RAW_ACC_EPOCH_LENGTHS_S) | set(ALLOWED_EPOCH_LENGTHS_S))
)


# --- Daily table (tables/daily.py output) -----------------------------------

DAILY_COLUMNS: list[str] = [
    "participant_id",
    "session_id",
    "date",
    "steps_total",
    "wear_minutes",
    "resting_hr",
    "n_valid_hours",
    "is_valid_day",
    "min_wear_fraction_per_hour",
    "min_valid_hours_per_day",
    "source",
]

DAILY_DTYPES: dict[str, str] = {
    "participant_id": ID_DTYPE,
    "session_id": ID_DTYPE,
    # Calendar date, naive local time, normalised to midnight -- the universal
    # join key across the canonical tables.
    "date": "datetime64[ns]",
    # Vendor daily summaries. Null on the accelerometer path, which has no
    # vendor-reported daily aggregate to pass through.
    #
    # steps_total is UNBOUNDED and NOT wear-gated: it sums every `steps` epoch
    # in the day, artefacts included. The canonical store is deliberately
    # uncleaned (a vendor source can report implausible hours of tens of
    # thousands of steps),
    # and the ceiling that nulls those lives in the ANALYSIS
    # layer (windowing/classical.py's `max_signal_value`, in the feature
    # store's config.json), never here. So a day whose only signal is one
    # artefact hour can clear a steps-based validity threshold, and its
    # total is many times too large with nothing on the row to say so. Any
    # consumer deriving the union validity rule (is_valid_day OR
    # steps_total >= 100) should derive it from `epochs` under the same
    # `max_signal_value` the sweep used, not from this column. A per-day
    # `n_epochs_implausible` here would be a schema change and needs the
    # agreement any schema change takes.
    "steps_total": "float64",
    "wear_minutes": "float64",
    "resting_hr": "float64",
    # Per-day validity, from tables/daily.py's build_daily_table(). The same
    # computation backs windowing/classical.py, which imports it -- one definition
    # of "valid day", not two.
    "n_valid_hours": "Int64",  # nullable int
    "is_valid_day": "bool",
    # The thresholds that produced is_valid_day, recorded PER ROW so the
    # decision is auditable standalone and re-deriving it at a different
    # threshold is a filter rather than a pipeline re-run -- the same
    # discipline as WINDOW_QC_*.
    "min_wear_fraction_per_hour": "float64",
    "min_valid_hours_per_day": "Int64",
    "source": "string",
}


# --- Coverage table (tables/coverage.py output) ------------------------------

#: One row per **session-day**: a calendar day on which a participant has at
#: least one epoch in one session. It answers the presence question -- which
#: days hold data, and from when to when -- which ``daily`` cannot (it drops
#: part-recorded edge days and pads days with no data). Every unit grid, and the
#: classical sweep's window placement, is computed from it. Derived from
#: ``epochs`` by the store writer, one table per resolution, never supplied.
COVERAGE_COLUMNS: list[str] = [
    "participant_id",
    "session_id",
    "date",
    "first_epoch",
    "last_epoch_end",
    "n_epochs",
    "epoch_length_s",
]

COVERAGE_DTYPES: dict[str, str] = {
    "participant_id": ID_DTYPE,
    # Provenance, never part of the key. Two sessions meeting on one calendar
    # day give two rows, told apart by first_epoch.
    "session_id": ID_DTYPE,
    # Naive local midnight, the universal join key.
    "date": "datetime64[ns]",
    # Start of the day's first epoch in this session, and end of its last
    # (that epoch's start plus epoch_length_s). A day is complete when the two
    # are its own midnight and the next; that is derived, never stored.
    "first_epoch": "datetime64[ns]",
    "last_epoch_end": "datetime64[ns]",
    "n_epochs": "int64",
    "epoch_length_s": "int64",
}

#: The coverage table's key. ``epochs`` is unique on
#: ``(participant_id, timestamp)``, so no two session-days of one participant
#: can start at the same epoch.
COVERAGE_KEY: list[str] = ["participant_id", "first_epoch"]


# --- Sessions table (optional; which participants row describes each session) --
# ADDITIVE schema change, agreed with the models developers. A store holds it
# only when its sessions are not the participants file's own: a pathway that
# cuts its sessions from the data, keyed by deployment, while the participants
# file is keyed by visit. Where a store has none, the participants file's
# `session_id` names the store's sessions itself. Written only by
# `io/canonical`; read by the label command and `check_tables`, never by a task
# or a model, since a label file already names the store's sessions.

#: The sessions table's columns. ``session_id`` is the **store's** session;
#: ``participants_session_id`` and ``participants_timestamp`` are the key of
#: the participants row describing it (``participants_timestamp`` empty when
#: the participants file has no ``timestamp``, ``participants_session_id``
#: empty when it has no ``session_id``).
SESSIONS_COLUMNS: list[str] = [
    "participant_id",
    "session_id",
    "participants_session_id",
    "participants_timestamp",
]

SESSIONS_DTYPES: dict[str, str] = {
    "participant_id": ID_DTYPE,
    "session_id": ID_DTYPE,
    "participants_session_id": ID_DTYPE,
    "participants_timestamp": "datetime64[ns]",
}

#: One row per store session.
SESSIONS_KEY: list[str] = ["participant_id", "session_id"]


# --- Participants table (long; the label source labeling.py joins from) -----

#: The canonical CORE of the participants table. A dataset's own
#: clinical/demographic columns are declared alongside these rather than
#: enumerated here -- fixing a cohort or feature definition in this module
#: would be a cohort-definition change requiring explicit sign-off.
#:
#: There is deliberately no ``source`` column here, unlike the other three
#: canonical tables. Those are *produced* by this package, so ``source`` is a
#: claim about how they were made; the participants table is **supplied** by
#: the dataset owner and validated by ``tables/participants.py``, so its
#: provenance is the file itself. Requiring a column no user-authored file
#: carries would make the gate unpassable by its only legitimate producer.
#: The one **required** column. ``session_id`` and ``timestamp`` are optional
#: and appear in :data:`PARTICIPANT_DTYPES` but not here -- that is how this
#: module says "optional, but typed if you supply it"
#: (see ``_assert_columns_and_dtypes``). Each one present extends the
#: uniqueness key; see :func:`participants_key`.
PARTICIPANT_COLUMNS: list[str] = [
    "participant_id",
]

PARTICIPANT_DTYPES: dict[str, str] = {
    # `participant_id`, the same name the other three canonical tables use.
    # All four must join on one key; labeling.py joins this table onto epochs,
    # and a name mismatch across the contract would guarantee a silent join
    # failure. A string, because that is what cohorts actually supply --
    # `sub-001`, `ABC_012`, `0000-ZZZ_000` -- and a numeric id is a string's
    # degenerate case rather than the other way round.
    "participant_id": ID_DTYPE,
    # OPTIONAL. Which deployment this row describes, for a study that records
    # its participants per session. Descriptive provenance that extends the
    # key, exactly as on the produced tables.
    "session_id": ID_DTYPE,
    # OPTIONAL. When this row's state became true. Its
    # presence is what makes the table LONG: multiple rows per participant, one
    # per state change.
    #
    # It cannot be required, because a cohort carrying only fixed demographics
    # has no honest value to put in it, and the retired
    # producer used to fill it with each subject's *recording start*, which
    # asserts that a person's demographics became true when their
    # accelerometer switched on. A column invented to satisfy a gate is the
    # "absence must not look like data" failure in its purest form.
    "timestamp": "datetime64[ns]",
    # OPTIONAL: the label span this row asserts, and the state
    # it asserts over it. The span columns never arrive without `label_state`;
    # `label_state` may arrive without them when `session_id` places it
    # instead. `label_mode` below is the one definition of which combinations
    # are accepted. This is the label source `labeling.py` joins onto windows --
    # see that module for the facts it derives and for why it derives facts
    # rather than classes.
    #
    # CLOSED, `[label_start, label_end]`, INCLUSIVE OF BOTH ENDS. The rest of
    # the package is uniformly half-open, and this is the one deliberate
    # exception: the participants file is written by a data owner who is not a
    # programmer, and a clinician recording "episode: 2022-08-01 to 2022-09-15"
    # means Sep 15 is an episode day. `labeling.py` converts to half-open once,
    # at read. Reading it half-open here would silently lose one day per span,
    # at every span, forever -- so `assert_canonical_participants` states the
    # convention in its error text.
    #
    # Midnight-aligned, and the gate REFUSES rather than rounds. An EHR date is
    # a calendar date; a value carrying 09:14:23 means the file is not what the
    # reader thinks it is, and rounding would hide that.
    "label_start": "datetime64[ns]",
    "label_end": "datetime64[ns]",
    # OPTIONAL. The state asserted over the span, or over the whole session in
    # session mode -- free text the owner chooses
    # (`well`, `prodrome`, `episode`, say), never a vocabulary this package
    # declares. `labeling.py` discovers the vocabulary from the values present.
    #
    # NULL MARKS A NON-LABEL ROW. The supplied file is one long table holding
    # demographics *and* label spans, so a demographics row carries no state and
    # contributes no day and no vocabulary entry. That is different from a row
    # explicitly naming "unknown", which is a state the owner chose and is
    # honoured as one.
    #
    # `ID_DTYPE` is borrowed for the dtype only -- this is NOT an identifier
    # and `_assert_identifier` must never be pointed at it. It never becomes a
    # path segment, and `ID_PATTERN` would reject the perfectly good state name
    # "major depressive episode" for containing spaces.
    "label_state": ID_DTYPE,
}

#: The supplied label span, closed at both ends. Both present or both absent --
#: :func:`assert_canonical_participants` refuses a half-declared span.
LABEL_SPAN_COLUMNS: tuple[str, str] = ("label_start", "label_end")

#: The state asserted over :data:`LABEL_SPAN_COLUMNS`, or over a session when
#: the cohort labels per deployment. Null marks a non-label row.
LABEL_STATE_COLUMN: str = "label_state"

#: The number a **value** label file asserts over a whole recording session (a
#: rating total, such as the Hamilton Depression Rating Scale's), where a state
#: file asserts :data:`LABEL_STATE_COLUMN` (``labeling.LABEL_KINDS``). ``float64``,
#: non-null and finite on every row of the file (``labeling.assert_label_file``).
#: Carried only by a session-mode label file (``labeling.LABEL_FILE_VALUE_SESSION_COLUMNS``;
#: span-mode value files are refused until the cohort that needs them):
#: outcome-side, never a column
#: of a canonical table, and not declared in :data:`PARTICIPANT_DTYPES`, since a
#: participants file holds a number in a column of its own, from which
#: ``riseup.run.labels --kind value`` writes the file. The name is
#: reserved in ``labeling.LABEL_VERSION_COLUMNS``, so no ``label_source_version``
#: moved when the kind was built.
LABEL_VALUE_COLUMN: str = "label_value"

#: A study's grouping of recording sessions into one assessment (a visit),
#: carried only by a session-mode **label file** (``labeling.LABEL_FILE_OCCASION_COLUMNS``):
#: outcome-side, never a column of a canonical table, and not
#: read from ``participants``. An identifier (:data:`ID_PATTERN`), of
#: :data:`ID_DTYPE`. The name the task layer's ``level: "occasion"`` scores by
#: (``riseup.models.schema.scoring_key``).
OCCASION_COLUMN: str = "occasion_id"


# --- Covariates table (supplied; read by tables/covariates.py) --------------
# ADDITIVE, and shared with `riseup/models/`: the clinical
# rung's table sources and `riseup/analysis/`'s balance report read it through
# `tables/covariates.py`. Like `participants`, the file is SUPPLIED by the
# dataset owner and never written by the package.
# Long, not wide: a person has many readings of one covariate, and a new
# covariate is a new `name`, never a new column. What a name means (its kind,
# unit and the records it was derived from) is in the root's
# `covariates.json` dictionary, not here.

#: The covariates table's columns, every one required. Unique on
#: ``(participant_id, date, name)``.
COVARIATES_COLUMNS: list[str] = ["participant_id", "date", "name", "value"]

COVARIATES_DTYPES: dict[str, str] = {
    "participant_id": ID_DTYPE,
    # The date the value was recorded, at midnight; a time of day is refused,
    # as on label spans. Read strictly before a unit's first day.
    "date": "datetime64[ns]",
    # A key of covariates.json. Not an identifier: never a path segment.
    "name": ID_DTYPE,
    # Finite; exactly 1.0 for an event or a count row.
    "value": "float64",
}


# --- Conformance gates ------------------------------------------------------
# The ONE coupling between an adapter and the rest of the package.
# An adapter is free-form inside; its only obligation
# is that its output passes the matching gate here. "Adapters should reuse
# existing functions" is an intention -- a check on the OUTPUT is a mechanism.
#
# Extra columns are permitted: the schema is a declared core plus a per-dataset
# channel set, so a dataset carrying additional channels is conformant. Missing
# or mistyped core columns are not.


class SchemaError(ValueError):
    """The error raised when a table does not conform to its declared schema; the message names the check it failed.

    It is a ``ValueError``, so a caller that catches ``ValueError`` catches it too.
    """


#: The disclosure floor: **the largest count of participants that is withheld**.
#: A count from 1 to this many may not be reported, and no summary statistic
#: may describe so few; a count of 0 may (All of Us's Data and Statistics
#: Dissemination Policy: "No participant count of 1 to 20 can be published or
#: distributed directly (a count of 0 is permitted)"). The **one** definition of
#: the floor, and :func:`is_withheld`, :func:`exceeds_floor` and
#: :func:`format_count` the one statement of its rule: every module and script
#: in the repository imports them from here, and a test refuses a second one.
#: Keeping to it is the researcher's job when they export, so RISE UP prints,
#: shows and stores every count exactly. It has two readers: the W&B sink,
#: which sends nothing computed over this many participants or fewer on any root
#: (``models.train.logging.wandb_sink.floor_for_root``), and a governed
#: cohort's own export code. A dataset root may declare its own
#: (``DisclosureFloor`` in ``dataset_description.json``, read by
#: ``io/canonical.dataset_disclosure_floor``), with the same meaning.
DISCLOSURE_FLOOR: int = 20

#: Epoch columns that must never be aggregated over time. ``mad`` is a
#: deviation about *each epoch's own mean*, so a mean, sd or cv of it over a
#: window is a different, smaller quantity carrying the same name; ENMO, a
#: per-sample mean, aggregates losslessly. The windowed sweep
#: refuses these as its signal (``windowing/classical.sweep_windows``), and
#: ``tables/epochs.aggregate_epochs`` nulls them at a coarser resolution.
NON_AGGREGABLE_SIGNALS: tuple[str, ...] = ("mad",)

#: ``night_qc_flags`` code for a night the device's vendor logged **more than
#: once** (the longer log is kept). A canonical flag value, so it is defined
#: here rather than in the adapter that emits it (the AoU vendor path):
#: a consumer such as the dashboard's wording reads
#: the contract, never a cohort's adapter. Deliberately outside
#: ``sensors/accelerometer/sleep_episodes.NIGHT_QC_FLAGS``, whose checks are
#: arithmetic on one interval row; this one is a property of the source rows
#: behind the night.
MULTI_LOG_FLAG: str = "MULTI_LOG_NIGHT"


def exceeds_floor(n, *, floor: int = DISCLOSURE_FLOOR):
    """Whether a statistic over ``n`` participants may be reported: more than ``floor`` of them.

    The rule for a value computed over people (a mean, a score, a row of
    results): it is reported only over more than the floor, so a statistic over
    nobody is not reported either. Elementwise on an array or a Series.

    Parameters
    ----------
    n : int or array-like
        The number of distinct participants a statistic is computed over.
    floor : int, optional
        The largest count withheld. Default :data:`DISCLOSURE_FLOOR`.

    Returns
    -------
    bool or array-like of bool

    Examples
    --------
    >>> exceeds_floor(21), exceeds_floor(20), exceeds_floor(0)
    (True, False, False)
    """
    return n > floor


def is_withheld(n, *, floor: int = DISCLOSURE_FLOOR):
    """Whether a count of ``n`` participants is withheld: from 1 to ``floor``.

    The rule for a count itself. Zero is not withheld: an empty split or an
    absent group describes nobody. Among positive counts it is the complement
    of :func:`exceeds_floor`. Elementwise on an array or a Series.

    Parameters
    ----------
    n : int or array-like
        The count.
    floor : int, optional
        The largest count withheld. Default :data:`DISCLOSURE_FLOOR`.

    Returns
    -------
    bool or array-like of bool

    Examples
    --------
    >>> is_withheld(1), is_withheld(20), is_withheld(21), is_withheld(0)
    (True, True, False, False)
    """
    return (n > 0) & (n <= floor)


def format_count(n: int, *, floor: int | None = DISCLOSURE_FLOOR) -> str:
    """Render a participant count without breaching the disclosure floor.

    A count of participants is a summary statistic. From 1 to ``floor``
    (:func:`is_withheld`) the number itself is withheld and rendered ``"≤20"``.
    Zero is shown as ``0``: an empty split or an absent group describes nobody.
    The one definition, so no two reports can render the same count
    differently.

    It is an export tool, for what a researcher is about to take out of a
    governed environment: a governed cohort's own export code calls it. Nothing
    else in ``riseup/`` does, since the package prints every count exactly.

    Parameters
    ----------
    n : int
        The count.
    floor : int or None, optional
        The largest count withheld. Default :data:`DISCLOSURE_FLOOR`. ``None``
        prints the count exactly.

    Returns
    -------
    str
        ``f"≤{floor}"`` from 1 to the floor; ``f"{n:,}"`` for zero, above the
        floor, or with no floor.

    Examples
    --------
    >>> format_count(1234)
    '1,234'
    >>> format_count(21)
    '21'
    >>> format_count(20)
    '≤20'
    >>> format_count(5)
    '≤20'
    >>> format_count(0)
    '0'
    >>> format_count(5, floor=None)
    '5'
    """
    if floor is not None and is_withheld(n, floor=floor):
        return f"≤{floor}"
    return f"{n:,}"


def listed(items: Iterable[object], *, quote: bool = False) -> str:
    """Write several items in a message, separated by commas, never as a Python list.

    The way a message of the gates and the dataset-folder checks names
    several things. Its reader is fixing a file, not reading Python:
    ``participant_id, date`` reads as the names it holds, where
    ``['participant_id', 'date']`` reads as code. A Python call's own
    argument checks (``must be one of``, an unknown table's name) keep
    Python's form, since their reader is writing Python.

    Parameters
    ----------
    items : iterable
        The items, in the order to print them.
    quote : bool, default False
        ``False`` prints each item bare, for names: columns, keys, files,
        dictionary keys. ``True`` quotes each one as Python would
        (``'NA'``), for values a file holds, which may contain a space or a
        comma, or be a token such as ``NA``, so their edges must show.

    Returns
    -------
    str
        The items separated by ``", "``; ``"none"`` when there are none.

    Examples
    --------
    >>> listed(["participant_id", "date"])
    'participant_id, date'
    >>> listed(["NA", "#N/A N/A"], quote=True)
    "'NA', '#N/A N/A'"
    >>> listed([])
    'none'
    """
    words = [repr(item) if quote else str(item) for item in items]
    return ", ".join(words) if words else "none"


def named_key(key: Iterable[str]) -> str:
    """Write a table's key in a message as the pages write it.

    A key of one column is its bare name, ``participant_id``; a key of several
    is the columns in brackets, ``(participant_id, date)``, as the rules and
    pages write a key, so a message and the page that explains it agree.

    Parameters
    ----------
    key : iterable of str
        The key's columns, in order.

    Returns
    -------
    str
        The key in words.

    Examples
    --------
    >>> named_key(["participant_id"])
    'participant_id'
    >>> named_key(["participant_id", "date"])
    '(participant_id, date)'
    """
    columns = [str(column) for column in key]
    return columns[0] if len(columns) == 1 else f"({listed(columns)})"


def _assert_columns_and_dtypes(
    df: pd.DataFrame,
    columns: list[str],
    dtypes: dict[str, str],
    table: str,
) -> None:
    """Shared structural check: required columns present, dtypes as declared.

    Parameters
    ----------
    df : pd.DataFrame
        The table to check.
    columns : list of str
        Required column names.
    dtypes : dict
        Column name -> pandas dtype string.
    table : str
        Table name, used in error messages.

    Raises
    ------
    SchemaError
        If a required column is missing or carries an unexpected dtype.
    """
    missing = [c for c in columns if c not in df.columns]
    if missing:
        raise SchemaError(
            f"{table}: missing required column(s) {listed(missing)}. "
            f"Required: {listed(columns)}. Got: {listed(df.columns)}"
        )
    # Iterate `dtypes`, not `columns`. A name declared in DTYPES but absent
    # from COLUMNS is this schema's way of saying "optional, but typed if you
    # supply it" -- `participants.timestamp` and `participants.session_id` are
    # exactly that. Iterating `columns` would leave them unchecked, which is
    # the "present-and-wrong reads as present-and-right" failure the gates
    # exist to prevent.
    wrong = {
        c: (dtypes[c], str(df[c].dtype))
        for c in dtypes
        if c in df.columns and str(df[c].dtype) != dtypes[c]
    }
    if wrong:
        detail = ", ".join(f"{c}: expected {exp!r}, got {got!r}" for c, (exp, got) in wrong.items())
        raise SchemaError(f"{table}: wrong dtype(s) -- {detail}")


def _assert_populated(df: pd.DataFrame, column: str, table: str) -> None:
    """Assert a column has no missing value and, for text, no empty one.

    The message names the column and counts the rows, as every check's does,
    and shows none of them.
    """
    if df.empty:
        return
    missing = int(df[column].isna().sum())
    if missing:
        raise SchemaError(f"{table}: {column!r} is missing on {missing:,} row(s); it must be filled on every row")
    if str(df[column].dtype) in ("string", "object"):
        empty = int((df[column].astype("string").str.len() == 0).sum())
        if empty:
            raise SchemaError(f"{table}: {column!r} is empty on {empty:,} row(s); it must be filled on every row")


def _assert_midnight(df: pd.DataFrame, column: str, table: str) -> None:
    """Assert every value of a date column is a calendar date, at midnight.

    The one definition of the rule for the date the canonical tables are joined
    on (``daily.date``, ``intervals.night_date``, ``coverage.date``). A missing
    value is not this check's: the caller refuses it first, as missing.
    """
    dates = df[column]
    timed = (dates.notna() & (dates.dt.normalize() != dates)).to_numpy(dtype=bool)
    if timed.any():
        offender = dates[timed].iloc[0]
        raise SchemaError(
            f"{table}: {column!r} must be a calendar date at midnight; found {int(timed.sum()):,} row(s) with a "
            f"time of day, the first {offender!r}"
        )


def _assert_on_epoch_grid(times: pd.Series, epoch_length_s: int, table: str) -> None:
    """Assert every time starts an epoch of ``epoch_length_s`` on the clock (:func:`_off_epoch_grid`)."""
    off_grid = _off_epoch_grid(times, epoch_length_s)
    if off_grid.any():
        raise SchemaError(
            f"{table}: every timestamp must lie on the {epoch_length_s} s epoch grid (a whole number of "
            f"epochs after midnight); found {int(off_grid.sum())} row(s) off it. The rows are "
            "deliberately not shown; the caller has the frame."
        )


def _assert_unique_key(df: pd.DataFrame, key: list[str], table: str) -> None:
    """Assert the table's primary key is unique."""
    if df.empty:
        return
    duplicated = df.duplicated(subset=key)
    if duplicated.any():
        n = int(duplicated.sum())
        # The count, never an example row: `key` contains participant_id, and a
        # SchemaError message lands in logs and tracebacks that get pasted
        # around. Individual-level identifiers may not leave the workbench,
        # and a duplicate-key diagnosis does not
        # need one -- the caller has the frame.
        raise SchemaError(
            f"{table}: key {named_key(key)} must be unique, found {n} duplicate row(s). "
            "The offending keys are deliberately not shown; inspect the frame "
            f"with .duplicated(subset={list(key)}, keep=False)."
        )


def _assert_monotonic_within_participant(
    df: pd.DataFrame, time_column: str, table: str
) -> None:
    """Assert ``time_column`` increases monotonically within each person."""
    if df.empty:
        return
    # The identifier is never cast, only counted -- it is a string now, and it
    # is withheld from the message below regardless.
    n = sum(
        not group.is_monotonic_increasing
        for _, group in df.groupby(PARTICIPANT_ID_COLUMN, sort=False)[time_column]
    )
    if n:
        # A count, not the ids -- same reasoning as _assert_unique_key above.
        raise SchemaError(
            f"{table}: {time_column!r} must be monotonically increasing within each "
            f"participant_id; not sorted for {n:,} participant(s). "
            "The participant_ids are deliberately not shown; sort with "
            f"df.sort_values(['participant_id', {time_column!r}])."
        )


def _assert_identifier(
    df: pd.DataFrame, column: str, table: str, *, required: bool
) -> None:
    """Assert an identifier column is path-safe, and populated if required.

    The dtype itself is already checked by :func:`_assert_columns_and_dtypes`;
    this adds the two properties a dtype cannot express.

    Parameters
    ----------
    df : pd.DataFrame
        The table to check.
    column : str
        Identifier column name -- ``participant_id`` or ``session_id``.
    table : str
        Table name, used in error messages.
    required : bool
        Whether every row must carry a value. ``participant_id`` is required;
        ``session_id`` is not, and ``<NA>`` there is meaningful (no session
        concept, or an aggregation whose rows disagreed).

    Raises
    ------
    SchemaError
        If a required value is missing or empty, or if any value falls outside
        :data:`ID_PATTERN`. The offending values are deliberately **not** shown
        -- they are individual-level identifiers, and a malformed-id diagnosis
        does not need one.
    """
    if column not in df.columns:
        return
    if required:
        _assert_populated(df, column, table)
    if df.empty:
        return
    values = df[column].dropna().astype("string")
    if values.empty:
        return
    bad = ~values.str.fullmatch(ID_PATTERN.pattern).fillna(False)
    if bad.any():
        raise SchemaError(
            f"{table}: {column!r} must match {ID_PATTERN.pattern} -- these ids "
            "land in filenames and path segments, so a value containing '/', a "
            f"space or a colon would produce a wrong or unwritable path. "
            f"{int(bad.sum())} row(s) do not match. The offending values are "
            "deliberately not shown; inspect the frame with "
            f"df[~df[{column!r}].astype('string').str.fullmatch("
            f"{ID_PATTERN.pattern!r}).fillna(True)]."
        )


#: Sentence appended to every label-span error. The closed-interval convention
#: is the single most likely source of a silent one-day error in the labelling
#: layer, so every message that could stem from it says so outright.
_LABEL_SPAN_CONVENTION: str = (
    "Dates are whole calendar days, and both ends count: a range ending on "
    "2022-09-15 includes that day."
)


def label_mode(df: pd.DataFrame, table: str = "participants") -> str:
    """Which labelling mode a supplied participants frame declares.

    Decided from **which columns exist**, never from their values, so it needs
    no data access and can run at file-validation time.

    | ``label_start``/``label_end`` | ``label_state`` | ``session_id`` | Mode |
    |---|---|---|---|
    | present | present | either | ``span`` |
    | absent | present | present | ``session`` |
    | absent | present | absent | **refuse** -- labels intended, nothing to place them by |
    | absent | absent | either | ``none`` |
    | present | absent | either | **refuse** -- spans with no state |

    The cases are **disjoint**, so no precedence rule between ``span`` and
    ``session`` is needed. Session mode is triggered by which *label-bearing*
    columns exist and **never** by the mere presence of ``session_id`` -- a
    participants file may carry that for provenance and would otherwise be forced into session
    mode even where the owner supplied spans.

    Mode ``none`` -- a cohort that supplied no labels at all -- is legitimate,
    and is what lets a self-supervised run proceed against an unlabelled root.
    That is exactly why a file which plainly intends labels but cannot be placed
    must **not** collapse into it: the run would complete, look healthy, and
    have silently discarded the labels.

    This lives in ``schema.py`` rather than ``labeling.py`` so that the gate and
    ``labeling.detect_label_mode`` share one definition of the rule. It is the
    only label logic here; everything downstream of placing a label is
    ``labeling.py``'s.

    Parameters
    ----------
    df : pd.DataFrame
        Candidate participants frame.
    table : str, optional
        Table name, used in error messages.

    Returns
    -------
    str
        ``"span"``, ``"session"`` or ``"none"``.

    Raises
    ------
    SchemaError
        On either refusal row, and on a half-declared span.
    """
    has_span = [c for c in LABEL_SPAN_COLUMNS if c in df.columns]
    has_state = LABEL_STATE_COLUMN in df.columns

    if has_span and len(has_span) != len(LABEL_SPAN_COLUMNS):
        missing = [c for c in LABEL_SPAN_COLUMNS if c not in df.columns]
        raise SchemaError(
            f"{table}: label span half-declared -- found {listed(has_span)}, missing "
            f"{listed(missing)}. A span needs both bounds. {_LABEL_SPAN_CONVENTION}"
        )

    if has_span and not has_state:
        raise SchemaError(
            f"{table}: the span ({listed(LABEL_SPAN_COLUMNS)}) supplied without "
            f"{LABEL_STATE_COLUMN!r}. A span with no state asserts a period of "
            "*something* without saying what, which no consumer can use. Add "
            f"{LABEL_STATE_COLUMN!r}, or drop the span columns if this file "
            "carries no labels."
        )

    if has_state and not has_span and SESSION_COLUMN not in df.columns:
        raise SchemaError(
            f"{table}: {LABEL_STATE_COLUMN!r} supplied with neither "
            f"the span ({listed(LABEL_SPAN_COLUMNS)}) nor {SESSION_COLUMN!r}, so there is no "
            "way to place the label in time. Supply the span (span mode) or "
            f"{SESSION_COLUMN!r} (session mode). This is refused rather than "
            "treated as an unlabelled cohort, because a run that silently "
            "discarded the labels would look exactly like a healthy one."
        )

    if has_span:
        return "span"
    if has_state:
        return "session"
    return "none"


def _assert_label_spans(df: pd.DataFrame, table: str) -> None:
    """Assert supplied label spans are midnight-aligned, ordered and disjoint.

    Three checks, all on rows that actually carry a span. Rows with a null
    ``label_state`` are **not** exempt from alignment -- a demographics row has
    no span at all, so a row carrying dates is making a claim either way.

    Non-overlap is checked on the half-open form, where it
    is exactly ``end_exclusive[i] <= start[i + 1]`` with no off-by-one. One
    ``label_state`` column means one state per day; an overlap is either a data
    error or a multi-condition file, and the second needs a discriminator
    column, not silent precedence between rows.
    """
    if not all(c in df.columns for c in LABEL_SPAN_COLUMNS):
        return
    start_col, end_col = LABEL_SPAN_COLUMNS

    for column in LABEL_SPAN_COLUMNS:
        values = df[column].dropna()
        if values.empty:
            continue
        # Refuse, never round. The count only -- a date on a person's row is
        # individual-level, and this diagnosis does not need one.
        n = int((values.dt.normalize() != values).sum())
        if n:
            raise SchemaError(
                f"{table}: {column!r} must be a calendar date normalised to "
                f"midnight, found {n} value(s) with a time component. These are "
                "refused rather than rounded: a time component means the file is "
                "not what the reader thinks it is. "
                f"{_LABEL_SPAN_CONVENTION}"
            )

    spans = df[[PARTICIPANT_ID_COLUMN, *LABEL_SPAN_COLUMNS]].dropna(
        subset=list(LABEL_SPAN_COLUMNS)
    )
    if spans.empty:
        return

    n_reversed = int((spans[end_col] < spans[start_col]).sum())
    if n_reversed:
        raise SchemaError(
            f"{table}: {end_col!r} precedes {start_col!r} on {n_reversed} row(s). "
            f"A single-day span is written with both bounds equal. "
            f"{_LABEL_SPAN_CONVENTION}"
        )

    # Sorted here rather than required of the file: a supplied table need not
    # arrive ordered, and demanding it would fail a legitimate file for a
    # property that costs nothing to establish.
    spans = spans.sort_values([PARTICIPANT_ID_COLUMN, start_col], kind="stable")
    end_exclusive = spans[end_col] + pd.Timedelta(1, "D")
    same_participant = (
        spans[PARTICIPANT_ID_COLUMN] == spans[PARTICIPANT_ID_COLUMN].shift(-1)
    )
    overlaps = same_participant & (end_exclusive > spans[start_col].shift(-1))
    n_overlapping = int(overlaps.sum())
    if n_overlapping:
        raise SchemaError(
            f"{table}: label spans overlap within a participant on "
            f"{n_overlapping} row pair(s). One {LABEL_STATE_COLUMN!r} column "
            "means one state per day, so an overlap has no single answer. If "
            "this file carries several conditions per person, it needs a "
            "discriminator column rather than overlapping spans. "
            f"{_LABEL_SPAN_CONVENTION} The offending rows are deliberately not "
            f"shown; inspect with df.sort_values(['{PARTICIPANT_ID_COLUMN}', "
            f"'{start_col}'])."
        )


def assert_label_rows_complete(df: pd.DataFrame, table: str) -> None:
    """Assert every span-mode row is a whole label or no label at all.

    In span mode a row is one of two things: a **label** (``label_state`` and
    both bounds present) or a **demographics row** (all three null). Anything
    between -- a state with a missing date, a date with no state, one bound
    only -- is a cell someone left blank, and it is refused rather than
    dropped: a timeline built from the rows that happen to be complete looks
    exactly like a healthy one, and nothing downstream can tell the two apart.
    Counts only, never rows. Session mode has no
    dates to check and is not this function's business.
    """
    if not all(c in df.columns for c in LABEL_SPAN_COLUMNS) or LABEL_STATE_COLUMN not in df.columns:
        return
    start_col, end_col = LABEL_SPAN_COLUMNS
    has_state = df[LABEL_STATE_COLUMN].notna()
    has_start = df[start_col].notna()
    has_end = df[end_col].notna()
    n_state_without_span = int((has_state & ~(has_start & has_end)).sum())
    n_span_without_state = int((~has_state & (has_start | has_end)).sum())
    if not (n_state_without_span or n_span_without_state):
        return
    # Written for whoever has to fix the file, which on a dashboard is a
    # researcher: only the clauses that apply, the columns explained, the
    # fix stated, no row shown. The pandas recipe is on the labels docs page.
    found, fixes = [], []
    if n_state_without_span:
        found.append(f"{n_state_without_span} row(s) with a label but an incomplete date range")
        fixes.append(f"either enter the missing date or clear the {LABEL_STATE_COLUMN!r} cell")
    if n_span_without_state:
        found.append(f"{n_span_without_state} row(s) with a start or end date but no label")
        fixes.append(f"either enter the {LABEL_STATE_COLUMN!r} or clear both dates")
    session_hint = (
        f" If you meant to label whole sessions rather than date ranges, remove "
        f"the two date columns and keep {SESSION_COLUMN!r} and "
        f"{LABEL_STATE_COLUMN!r}; each row then labels one entire session."
        if SESSION_COLUMN in df.columns
        else ""
    )
    raise SchemaError(
        f"{table}: the file labels by date range (it has {start_col!r} and "
        f"{end_col!r} columns), and it has {' and '.join(found)}. Labels are "
        f"written in three columns: {LABEL_STATE_COLUMN!r} is the status (for "
        f"example 'episode' or 'euthymic'), {start_col!r} is the first day it "
        f"applies, and {end_col!r} is the last day it applies, included. A row "
        "must either fill in all three, or leave all three empty (a row that only "
        "carries demographics). RISE UP does not guess a date or skip these rows, "
        "because a label that silently disappears would make the results look "
        f"correct when they are not. To fix it, open the file and {'; '.join(fixes)}."
        f"{session_hint} {_LABEL_SPAN_CONVENTION}"
    )


def participants_key(df: pd.DataFrame) -> list[str]:
    """The uniqueness key for a supplied ``participants`` frame.

    ``participant_id``, plus whichever of ``session_id``, ``timestamp`` and the
    label span the study actually supplied. All are optional (a cohort may have
    no session concept, and a cohort carrying only fixed demographics has no
    meaningful per-row timestamp), and each **extends** the key
    rather than replacing part of it.

    ``label_start``/``label_end`` are load-bearing rather than cosmetic: a
    cohort supplying three spans per participant (well, prodrome, episode, say)
    has three rows for one participant, which fails the uniqueness gate outright without them.

    Checking ``(participant_id, session_id)`` and ``(participant_id,
    timestamp)`` as two separate keys would reject a legitimate table: a
    participant with two time-stamped rows inside one session fails the first
    while satisfying what the table actually means.

    Parameters
    ----------
    df : pd.DataFrame
        Candidate participants table.

    Returns
    -------
    list of str
        The key columns, in order.
    """
    key = [PARTICIPANT_ID_COLUMN]
    # `label_start`/`label_end` extend the key for a reason that is
    # LOAD-BEARING, not cosmetic: a cohort supplying three spans per participant
    # has THREE rows for one participant, and without the span in the key
    # that table fails the uniqueness gate outright. Anyone tempted to
    # "simplify" the key back to (participant_id, timestamp) breaks every
    # labelled cohort. See labeling.py.
    for optional in (SESSION_COLUMN, "timestamp", *LABEL_SPAN_COLUMNS):
        if optional in df.columns:
            key.append(optional)
    return key


def _off_epoch_grid(times: pd.Series, epoch_length_s: int) -> pd.Series:
    """Which instants are not a whole number of epochs after their own midnight.

    The one definition of "on the epoch grid", for ``epochs.timestamp`` and for
    the coverage table's day spans alike: an hourly epoch starts on the hour, a
    minute epoch on the minute. The day's next midnight is on the grid.
    """
    return (times - times.dt.normalize()) % pd.Timedelta(epoch_length_s, "s") != pd.Timedelta(0)


def _overlapping_session_days(days: pd.DataFrame) -> pd.Series:
    """Which session-days start before the previous one of the same participant ends.

    The one definition of "two sessions of one participant overlap in time",
    for the coverage table's rows and for an epochs table's session-days
    (``tables/coverage.build_coverage_table``) alike. Each row is a span
    ``[first_epoch, last_epoch_end)``; the rows must be sorted by
    ``(participant_id, first_epoch)``, and an overlap between any two of a
    participant's rows then shows as one between neighbours.
    """
    same_person = days[PARTICIPANT_ID_COLUMN].eq(days[PARTICIPANT_ID_COLUMN].shift())
    starts_early = days["first_epoch"] < days["last_epoch_end"].shift()
    return pd.Series(
        same_person.to_numpy(dtype=bool, na_value=False) & starts_early.to_numpy(dtype=bool, na_value=False),
        index=days.index,
    )


def assert_epoch_keys(df: pd.DataFrame, *, epoch_length_s: int | None = None) -> None:
    """Check the columns that place an ``epochs`` row: ``participant_id``, ``session_id`` and ``timestamp``.

    The rules of :func:`assert_canonical_epochs` that these three columns
    decide alone: each is present with its declared type; ``participant_id`` is
    filled on every row, and the identifiers are path-safe
    (:func:`_assert_identifier`); no ``timestamp`` is missing; there is one row
    per participant and ``timestamp``; and, given ``epoch_length_s``, every
    ``timestamp`` starts an epoch of that length on the clock. The one
    definition of them: the epochs gate runs this, and so does deriving the
    coverage table from epochs that never passed the gate (a study's own
    tables, ``io/canonical.derive_coverage`` with ``check_epochs``), which
    reads only these columns.

    Parameters
    ----------
    df : pd.DataFrame
        The table, or only its three key columns.
    epoch_length_s : int, optional
        The epoch length the rows must lie on, in seconds. ``None`` leaves the
        grid unchecked: the gate checks it once it has read the table's one
        epoch length.

    Raises
    ------
    SchemaError
        If a rule is broken. Messages carry counts, never identifiers or times.
    """
    keys = [PARTICIPANT_ID_COLUMN, SESSION_COLUMN, "timestamp"]
    _assert_columns_and_dtypes(df, keys, {column: EPOCH_DTYPES[column] for column in keys}, "epochs")
    _assert_identifier(df, PARTICIPANT_ID_COLUMN, "epochs", required=True)
    _assert_identifier(df, SESSION_COLUMN, "epochs", required=False)
    # Before the key: two missing times of one participant would otherwise read as a duplicated row, and one as
    # rows out of time order.
    _assert_populated(df, "timestamp", "epochs")
    _assert_unique_key(df, [PARTICIPANT_ID_COLUMN, "timestamp"], "epochs")
    if epoch_length_s is not None and not df.empty:
        _assert_on_epoch_grid(df["timestamp"], int(epoch_length_s), "epochs")


def assert_canonical_epochs(df: pd.DataFrame) -> None:
    """Check an ``epochs`` table against the canonical schema.

    Use it on a table you made yourself, to learn whether RISE UP accepts it
    and, if not, why. The function returns nothing when the table conforms,
    and raises an error that names the first check to fail when it does not.
    ``riseup.preprocessing.write_canonical_tables`` runs the same check before
    it writes the table.

    An ``epochs`` table has one row per participant and epoch, an *epoch*
    being a fixed slice of time, such as a minute, that one row summarises.
    The function checks the table's form, never its measurements, so a column
    of impossible values passes. It checks that:

    - every canonical column is present and has its declared type, both
      listed under Parameters;
    - ``participant_id`` and ``source`` are filled on every row (``source``
      names the study and the device that a row came from);
    - ``participant_id``, and ``session_id`` where it is filled, are made of
      letters, digits, ``.``, ``_`` and ``-`` only, because identifiers end
      up in file names. A *session* is one deployment of a device on a
      participant; where a row has none, leave ``session_id`` missing, since
      an empty text is refused;
    - there is one row per participant and ``timestamp``, and each
      participant's rows are in time order, with no ``timestamp`` missing;
    - the table holds one epoch length, ``epoch_length_s``, and it is 1, 5,
      10, 15, 30, 60, 300, 900, 1800 or 3600 seconds;
    - every ``timestamp``, the start of its epoch, falls a whole number of
      epochs after midnight, so that a minute epoch starts on the minute and
      an hourly one on the hour;
    - no two sessions of one participant overlap within a day: on each day,
      one session's epochs end before the next session's begin. A
      participant's rows with no ``session_id`` count as one session.

    Parameters
    ----------
    df : pandas.DataFrame
        The table to check. Its columns and their types, in the canonical
        order, are ``participant_id`` and ``session_id`` (``string``);
        ``timestamp`` (``datetime64[ns]``); ``epoch_length_s`` (``int64``);
        ``enmo``, ``mad``, ``steps``, ``hr_avg``, ``temp_avg``,
        ``eda_scl_mean``, ``eda_valid_fraction``, ``eda_scr_count``,
        ``eda_scr_amplitude_sum`` and ``bvp_quality_mean`` (``float64``);
        ``n_valid_minutes`` (``Int64``); ``wear_flag`` (``boolean``);
        ``sleep_stage`` and ``source`` (``string``). ``timestamp`` is the
        local clock time at which the epoch starts, held without a time
        zone: a column with a time zone, UTC included, is refused for its
        type. A column that the device does not measure is present and
        empty. The order of the columns is not checked, other columns are
        allowed and not checked, and a table that has every column and no
        rows conforms. The user guide's page "The canonical tables" says
        what each column means and its unit.

    Returns
    -------
    None
        Nothing is returned when the table conforms.

    Raises
    ------
    riseup.preprocessing.SchemaError
        If a check fails. The first check to fail raises, so a table with
        several problems reports them one call at a time. The message names
        the check and, where rows fail it, says how many; it shows no row and
        no identifier. A missing ``timestamp`` is named as missing:
        ``epochs: 'timestamp' is missing on 2 row(s)``. ``SchemaError`` is a
        subclass of ``ValueError``.

    See Also
    --------
    - ``riseup.preprocessing.write_canonical_tables``: write the table into a
      dataset folder, after the same check.
    - ``riseup.preprocessing.read_canonical_tables``: read a folder's tables;
      with ``validate=True`` it runs this check on the table it reads.

    Notes
    -----
    A type is compared by the name that pandas gives it, so a near miss is
    refused: text must be pandas' ``string`` type, not ``object``, and a time
    must be held to the nanosecond and without a time zone, as
    ``datetime64[ns]``. ``Int64`` and ``boolean``, with their capital and
    their full spelling, are pandas' types for whole numbers and true-or-false
    values that may be missing. Convert a column with
    ``df = df.astype({"timestamp": "datetime64[ns]"})``.

    A missing ``wear_flag`` is accepted. It says that the source could not
    tell whether the device was worn, which is not the same as not worn.

    Examples
    --------
    The examples use a demo dataset of four invented people. Make it first,
    in a terminal:

    ```bash
    python -m riseup.run.demo --data-root riseup-demo-episodic --kind episodic --participants 4
    ```

    Its minute table conforms, so the call returns nothing and prints
    nothing:

    >>> from riseup.preprocessing import assert_canonical_epochs, read_canonical_tables
    >>> epochs = read_canonical_tables("riseup-demo-episodic", tables=["epochs"], epoch_length_s=60)["epochs"]
    >>> assert_canonical_epochs(epochs)

    Without one of its columns the table is refused, and the message says
    which column is missing:

    >>> assert_canonical_epochs(epochs.drop(columns="wear_flag"))
    Traceback (most recent call last):
        ...
    riseup.preprocessing.schema.SchemaError: epochs: missing required column(s) wear_flag. Required: participant_id, session_id, timestamp, …

    To make a table of your own, start from the columns that your device
    measures, then add every other canonical column, empty, with its type.
    Here an invented watch counts steps and measures heart rate each minute,
    and nothing else:

    >>> import pandas as pd
    >>> mine = pd.DataFrame(
    ...     {
    ...         "participant_id": ["sub-001", "sub-001"],
    ...         "timestamp": pd.to_datetime(["2025-03-01 08:00", "2025-03-01 08:01"]),
    ...         "epoch_length_s": [60, 60],
    ...         "steps": [12.0, 0.0],
    ...         "hr_avg": [71.5, 68.0],
    ...         "source": ["mystudy_mywatch", "mystudy_mywatch"],
    ...     }
    ... )
    >>> mine = mine.astype({"participant_id": "string", "source": "string"})
    >>> unmeasured = {
    ...     "session_id": "string", "enmo": "float64", "mad": "float64", "temp_avg": "float64",
    ...     "eda_scl_mean": "float64", "eda_valid_fraction": "float64", "eda_scr_count": "float64",
    ...     "eda_scr_amplitude_sum": "float64", "bvp_quality_mean": "float64",
    ...     "n_valid_minutes": "Int64", "wear_flag": "boolean", "sleep_stage": "string",
    ... }
    >>> for column, dtype in unmeasured.items():
    ...     mine[column] = pd.Series(None, index=mine.index, dtype=dtype)
    >>> assert_canonical_epochs(mine)
    >>> mine[["timestamp", "steps", "enmo", "wear_flag"]]
                timestamp  steps  enmo  wear_flag
    0 2025-03-01 08:00:00   12.0   NaN       <NA>
    1 2025-03-01 08:01:00    0.0   NaN       <NA>
    """
    # `wear_flag` is deliberately not checked beyond its dtype. Its *semantics* differ by source -- a physical
    # claim (device on a body) on the accelerometer path, a data-quality claim (enough reported signal) on the
    # vendor path -- which cannot be checked mechanically from the frame alone; it is documented on the column
    # and must be respected by whoever computes a wear-adherence statistic. And it is nullable: `<NA>` is not
    # rejected here, since "the source could not determine wear" is a legitimate answer for a whole recording,
    # and the gate's job is to refuse malformed tables, not honest gaps. See WEAR_FLAG_STATES.
    _assert_columns_and_dtypes(df, EPOCH_COLUMNS, EPOCH_DTYPES, "epochs")
    _assert_populated(df, "source", "epochs")
    assert_epoch_keys(df)
    _assert_monotonic_within_participant(df, "timestamp", "epochs")

    # An empty frame with the right columns and dtypes is conformant: "no data" is a legitimate result, and
    # padding it into fake rows is the failure this schema exists to prevent.
    if df.empty:
        return

    # One resolution per table is a hard rule, not a convention: mixing a 60 s and a 3600 s row in one table
    # means downstream QC thresholds silently mean two different things.
    lengths = df["epoch_length_s"].unique()
    if len(lengths) != 1:
        raise SchemaError(
            f"epochs: exactly one epoch_length_s per table; "
            f"got {listed(sorted(int(x) for x in lengths))}. Two resolutions means two tables."
        )
    length = int(lengths[0])
    if length not in ALLOWED_CANONICAL_EPOCH_LENGTHS_S:
        raise SchemaError(
            f"epochs: epoch_length_s={length} is not one of "
            f"{listed(ALLOWED_CANONICAL_EPOCH_LENGTHS_S)}"
        )
    # Off the grid, two epochs of one participant can overlap one another and the bins of every other table
    # at that resolution; the coverage table, built from these timestamps, refuses such a store too, and
    # checking here names the problem where it is.
    _assert_on_epoch_grid(df["timestamp"], length, "epochs")
    # Imported here: tables/coverage imports this module.
    from riseup.preprocessing.tables import coverage as coverage_table

    # The session rule is the coverage gate's, applied to the session-days this table puts on record
    # (`tables/coverage.build_coverage_table`): a session's span on a date runs from its first epoch there to
    # the end of its last, and no other session of the participant may start inside it. A unique
    # `(participant_id, timestamp)` key catches two deployments over the same epochs, but not two interleaved
    # ones (one recording 08:00-10:00 and 14:00-16:00, the other 11:00-12:00 the same day); one ending and the
    # next beginning on the same date is a handover, not an overlap.
    overlapping = _overlapping_session_days(coverage_table.build_coverage_table(df, length))
    if overlapping.any():
        raise SchemaError(
            "epochs: two sessions of one participant overlap within a day (one session's epochs "
            "fall between the first and last epoch another session has on that date); found "
            f"{int(overlapping.sum())} session-day(s). The rows are deliberately not shown; the "
            "caller has the frame."
        )


def assert_canonical_intervals(df: pd.DataFrame) -> None:
    """Check an ``intervals`` table against the canonical schema.

    Use it on a table you made yourself, to learn whether RISE UP accepts it
    and, if not, why. The function returns nothing when the table conforms,
    and raises an error that names the first check to fail when it does not.
    ``riseup.preprocessing.write_canonical_tables`` runs the same check before
    it writes the table.

    An ``intervals`` table has one row per participant and night: the night's
    sleep, with when it began and ended. The function checks the table's
    form, never its measurements. It checks that:

    - every canonical column is present and has its declared type, both
      listed under Parameters;
    - ``participant_id`` and ``source`` are filled on every row (``source``
      names the study and the device that a row came from);
    - ``participant_id``, and ``session_id`` where it is filled, are made of
      letters, digits, ``.``, ``_`` and ``-`` only, because identifiers end
      up in file names. A *session* is one deployment of a device on a
      participant; where a row has none, leave ``session_id`` missing, since
      an empty text is refused;
    - there is one row per participant and ``night_date``, the date that the
      night is recorded under, with no ``night_date`` missing;
    - every ``night_date`` is a calendar date with no time of day, because
      the canonical tables are joined on the date;
    - no night ends before it begins: where both are filled, ``sleep_onset``
      is not after ``wake_time``.

    Parameters
    ----------
    df : pandas.DataFrame
        The table to check. Its columns and their types, in the canonical
        order, are ``participant_id`` and ``session_id`` (``string``);
        ``night_date``, ``sleep_onset`` and ``wake_time``
        (``datetime64[ns]``); ``TST``, ``WASO``, ``sleep_efficiency`` and
        ``sleep_latency`` (``float64``); ``midpoint`` (``datetime64[ns]``);
        ``coverage_fraction``, ``TST_epoch``, ``WASO_epoch``,
        ``sleep_latency_epoch`` and ``sleep_efficiency_epoch`` (``float64``);
        ``night_qc_pass`` (``bool``); ``night_qc_flags`` and ``source``
        (``string``); ``prv_rmssd_mean``, ``prv_rmssd_sd``, ``prv_sdnn_mean``
        and ``prv_sdnn_sd`` (``float64``); ``prv_n_windows_valid``,
        ``prv_n_windows_total`` and ``prv_window_length_s`` (``Int64``). A
        column that the device does not measure is present and empty, except
        ``night_qc_pass``, which says true or false on every row. The order
        of the columns is not checked, other columns are allowed and not
        checked, and a table that has every column and no rows conforms: a
        participant with no night of sleep on record has no row. The user
        guide's page "The canonical tables" says what each column means and
        its unit.

    Returns
    -------
    None
        Nothing is returned when the table conforms.

    Raises
    ------
    riseup.preprocessing.SchemaError
        If a check fails. The first check to fail raises, so a table with
        several problems reports them one call at a time. The message names
        the check and, where rows fail it, says how many; it shows no row and
        no identifier, except that for a ``night_date`` with a time of day it
        shows the first such value. A missing ``night_date`` is named as
        missing: ``intervals: 'night_date' is missing on 1 row(s)``.
        ``SchemaError`` is a subclass of ``ValueError``.

    See Also
    --------
    - ``riseup.preprocessing.write_canonical_tables``: write the table into a
      dataset folder, after the same check.
    - ``riseup.preprocessing.read_canonical_tables``: read a folder's tables;
      with ``validate=True`` it runs this check on the table it reads.

    Notes
    -----
    A type is compared by the name that pandas gives it, so a near miss is
    refused: text must be pandas' ``string`` type, not ``object``, and a time
    must be held to the nanosecond and without a time zone, as
    ``datetime64[ns]``. ``Int64`` is pandas' type for whole numbers that may
    be missing. ``bool`` is the plain true-or-false type, which has no missing
    value; pandas' ``boolean`` is refused in its place. Convert a column with
    ``df = df.astype({"night_date": "datetime64[ns]"})``.

    The rows may be in any order: unlike ``epochs`` and ``daily``, this table
    is not required to be in time order.

    ``night_date`` is checked as ``riseup.preprocessing.assert_canonical_daily``
    checks ``date``: filled on every row, and at midnight. ``sleep_onset`` and
    ``wake_time`` may be missing; the order of the two is checked only where
    both are filled.

    Examples
    --------
    The examples use a demo dataset of four invented people. Make it first,
    in a terminal:

    ```bash
    python -m riseup.run.demo --data-root riseup-demo-episodic --kind episodic --participants 4
    ```

    Its table of nights conforms, so the call returns nothing and prints
    nothing:

    >>> from riseup.preprocessing import assert_canonical_intervals, read_canonical_tables
    >>> intervals = read_canonical_tables("riseup-demo-episodic", tables=["intervals"])["intervals"]
    >>> assert_canonical_intervals(intervals)

    With the two times exchanged, every night ends before it begins, and the
    table is refused:

    >>> swapped = intervals.rename(columns={"sleep_onset": "wake_time", "wake_time": "sleep_onset"})
    >>> assert_canonical_intervals(swapped)
    Traceback (most recent call last):
        ...
    riseup.preprocessing.schema.SchemaError: intervals: sleep_onset must not be after wake_time, found 28 inverted interval(s). …
    """
    # Currently the sleep-episode table: the interval table with one hard-coded interval type.
    _assert_columns_and_dtypes(df, SLEEP_EPISODE_COLUMNS, SLEEP_EPISODE_DTYPES, "intervals")
    _assert_populated(df, "source", "intervals")
    _assert_identifier(df, PARTICIPANT_ID_COLUMN, "intervals", required=True)
    _assert_identifier(df, SESSION_COLUMN, "intervals", required=False)
    # `night_date` is the date a night joins the other tables on, checked as `daily.date` is: present before the
    # key (two missing dates of one participant would read as the same night), then at midnight.
    _assert_populated(df, "night_date", "intervals")
    _assert_unique_key(df, ["participant_id", "night_date"], "intervals")

    # Empty is conformant: nights with no detected TSO are omitted entirely rather than padded, so a subject
    # with no detectable sleep legitimately contributes no rows.
    if df.empty:
        return

    _assert_midnight(df, "night_date", "intervals")

    both_present = df["sleep_onset"].notna() & df["wake_time"].notna()
    inverted = both_present & (df["sleep_onset"] > df["wake_time"])
    if inverted.any():
        # The count only -- same governance reasoning as _assert_unique_key.
        # One row's two timestamps as an example would carry no identifier,
        # but they are the bounds of one person's night, in a traceback that
        # gets pasted around. The caller has the frame; the diagnosis does not
        # need the row.
        raise SchemaError(
            f"intervals: sleep_onset must not be after wake_time, "
            f"found {int(inverted.sum())} inverted interval(s). The offending "
            "rows are deliberately not shown; inspect the frame with "
            "df[df['sleep_onset'] > df['wake_time']]."
        )


def assert_canonical_daily(df: pd.DataFrame) -> None:
    """Check a ``daily`` table against the canonical schema.

    Use it on a table you made yourself, to learn whether RISE UP accepts it
    and, if not, why. The function returns nothing when the table conforms,
    and raises an error that names the first check to fail when it does not.
    ``riseup.preprocessing.write_canonical_tables`` runs the same check before
    it writes the table.

    A ``daily`` table has one row per participant and calendar day: how long
    the device was worn that day, and whether the day counts as valid. The
    function checks the table's form, never its measurements. It checks that:

    - every canonical column is present and has its declared type, both
      listed under Parameters;
    - ``participant_id`` and ``source`` are filled on every row (``source``
      names the study and the device that a row came from);
    - ``participant_id``, and ``session_id`` where it is filled, are made of
      letters, digits, ``.``, ``_`` and ``-`` only, because identifiers end
      up in file names. A *session* is one deployment of a device on a
      participant; where a row has none, leave ``session_id`` missing, since
      an empty text is refused;
    - there is one row per participant and ``date``, and each participant's
      rows are in date order, with no ``date`` missing;
    - every ``date`` is a calendar date with no time of day, because the
      canonical tables are joined on it.

    Parameters
    ----------
    df : pandas.DataFrame
        The table to check. Its columns and their types, in the canonical
        order, are ``participant_id`` and ``session_id`` (``string``);
        ``date`` (``datetime64[ns]``); ``steps_total``, ``wear_minutes`` and
        ``resting_hr`` (``float64``); ``n_valid_hours`` (``Int64``);
        ``is_valid_day`` (``bool``); ``min_wear_fraction_per_hour``
        (``float64``); ``min_valid_hours_per_day`` (``Int64``); ``source``
        (``string``). A column that the device does not measure is present
        and empty, except ``is_valid_day``, which says true or false on every
        row. The order of the columns is not checked, other columns are
        allowed and not checked, and a table that has every column and no
        rows conforms. The user guide's page "The canonical tables" says what
        each column means and its unit.

    Returns
    -------
    None
        Nothing is returned when the table conforms.

    Raises
    ------
    riseup.preprocessing.SchemaError
        If a check fails. The first check to fail raises, so a table with
        several problems reports them one call at a time. The message names
        the check and, where rows fail it, says how many; it shows no row and
        no identifier, except that for a ``date`` with a time of day it shows
        the first such value. A missing ``date`` is named as missing:
        ``daily: 'date' is missing on 1 row(s)``. ``SchemaError`` is a
        subclass of ``ValueError``.

    See Also
    --------
    - ``riseup.preprocessing.write_canonical_tables``: write the table into a
      dataset folder, after the same check.
    - ``riseup.preprocessing.read_canonical_tables``: read a folder's tables;
      with ``validate=True`` it runs this check on the table it reads.
    - ``riseup.preprocessing.build_daily_table``: make one participant's
      ``daily`` rows from their ``epochs`` rows.

    Notes
    -----
    A type is compared by the name that pandas gives it, so a near miss is
    refused: text must be pandas' ``string`` type, not ``object``, and a date
    must be held to the nanosecond and without a time zone, as
    ``datetime64[ns]``. ``Int64`` is pandas' type for whole numbers that may
    be missing. ``bool`` is the plain true-or-false type, which has no missing
    value; pandas' ``boolean`` is refused in its place. Convert a column with
    ``df = df.astype({"date": "datetime64[ns]"})``.

    Examples
    --------
    The examples use a demo dataset of four invented people. Make it first,
    in a terminal:

    ```bash
    python -m riseup.run.demo --data-root riseup-demo-episodic --kind episodic --participants 4
    ```

    Its table of days conforms, so the call returns nothing and prints
    nothing:

    >>> from riseup.preprocessing import assert_canonical_daily, read_canonical_tables
    >>> daily = read_canonical_tables("riseup-demo-episodic", tables=["daily"])["daily"]
    >>> assert_canonical_daily(daily)

    With one day entered twice, the table is refused:

    >>> import pandas as pd
    >>> assert_canonical_daily(pd.concat([daily, daily.head(1)]))
    Traceback (most recent call last):
        ...
    riseup.preprocessing.schema.SchemaError: daily: key (participant_id, date) must be unique, found 1 duplicate row(s). …
    """
    _assert_columns_and_dtypes(df, DAILY_COLUMNS, DAILY_DTYPES, "daily")
    _assert_populated(df, "source", "daily")
    _assert_identifier(df, PARTICIPANT_ID_COLUMN, "daily", required=True)
    _assert_identifier(df, SESSION_COLUMN, "daily", required=False)
    # Before the key and the order: a missing date would otherwise read as a duplicated day or rows out of order.
    _assert_populated(df, "date", "daily")
    _assert_unique_key(df, ["participant_id", "date"], "daily")
    _assert_monotonic_within_participant(df, "date", "daily")

    if df.empty:
        return

    _assert_midnight(df, "date", "daily")


def assert_canonical_coverage(df: pd.DataFrame) -> None:
    """Assert a table conforms to the canonical coverage schema.

    Checks columns and dtypes; identifiers; a unique
    ``(participant_id, first_epoch)`` key, sorted within each participant; a
    single allowed ``epoch_length_s``; every ``date`` at midnight; each row's
    span ``[first_epoch, last_epoch_end)`` inside its own calendar day and on
    the epoch grid, holding at most as many epochs as it has slots; and no two
    rows of one participant overlapping in time.

    The last check is what ``session_id`` would otherwise protect. It is never
    part of the key (two sessions may share a calendar day, each with its own
    row), so two deployments recorded over the same hours are caught here, as
    a duplicate timestamp is caught in ``epochs``. It is one rule
    (:func:`_overlapping_session_days`), and :func:`assert_canonical_epochs`
    applies it to the session-days an epochs table would produce, so a store
    is refused there before its coverage table is built.

    Parameters
    ----------
    df : pd.DataFrame
        Candidate coverage table. Empty is conformant.

    Raises
    ------
    SchemaError
        If any check fails. Messages carry counts, never identifiers or times.
    """
    table = "coverage"
    _assert_columns_and_dtypes(df, COVERAGE_COLUMNS, COVERAGE_DTYPES, table)
    _assert_identifier(df, PARTICIPANT_ID_COLUMN, table, required=True)
    _assert_identifier(df, SESSION_COLUMN, table, required=False)
    for column in ("date", "first_epoch", "last_epoch_end", "n_epochs", "epoch_length_s"):
        _assert_populated(df, column, table)
    _assert_unique_key(df, COVERAGE_KEY, table)
    _assert_monotonic_within_participant(df, "first_epoch", table)

    if df.empty:
        return

    lengths = df["epoch_length_s"].unique()
    if len(lengths) != 1:
        raise SchemaError(
            f"{table}: exactly one epoch_length_s per table; got "
            f"{listed(sorted(int(x) for x in lengths))}. Two resolutions means two tables."
        )
    length = int(lengths[0])
    if length not in ALLOWED_CANONICAL_EPOCH_LENGTHS_S:
        raise SchemaError(f"{table}: epoch_length_s={length} is not one of {listed(ALLOWED_CANONICAL_EPOCH_LENGTHS_S)}")

    def _refuse(mask: pd.Series, what: str) -> None:
        if mask.any():
            raise SchemaError(
                f"{table}: {what}; found {int(mask.sum())} row(s). The rows are "
                "deliberately not shown; the caller has the frame."
            )

    _assert_midnight(df, "date", table)
    date = df["date"]
    first, end = df["first_epoch"], df["last_epoch_end"]
    _refuse(
        (first < date) | (first >= end) | (end > date + pd.Timedelta(1, "D")),
        "each row's [first_epoch, last_epoch_end) must be non-empty and lie inside its own date",
    )
    step = pd.Timedelta(length, "s")
    _refuse(
        _off_epoch_grid(first, length) | _off_epoch_grid(end, length),
        f"first_epoch and last_epoch_end must lie on the {length} s epoch grid",
    )
    slots = (end - first) // step
    _refuse((df["n_epochs"] < 1) | (df["n_epochs"] > slots), "n_epochs must be between 1 and the slots its span holds")

    _refuse(
        _overlapping_session_days(df),
        "two rows of one participant overlap in time (two sessions recorded over the same epochs)",
    )


def assert_canonical_sessions(df: pd.DataFrame) -> None:
    """Check a ``sessions`` table against the canonical schema.

    Use it on a table you made yourself, to learn whether RISE UP accepts it
    and, if not, why. The function returns nothing when the table conforms,
    and raises an error that names the first check to fail when it does not.
    ``riseup.preprocessing.write_canonical_tables`` runs the same check before
    it writes the table.

    A ``sessions`` table is optional, and most studies have none. A *session*
    is one deployment of a device on a participant, and usually the
    participants file names each one in its ``session_id`` column. A study
    needs this table when it does not: when the sessions of the canonical
    tables were cut from the recordings themselves, say, while the
    participants file has one row per study visit. The table then has one row
    per participant and session, saying which row of the participants file
    describes that session. The function checks that:

    - every column is present and has its declared type, both listed under
      Parameters;
    - ``participant_id`` and ``session_id`` are filled on every row;
    - ``participant_id``, ``session_id``, and ``participants_session_id``
      where it is filled, are made of letters, digits, ``.``, ``_`` and ``-``
      only, because identifiers end up in file names; an empty text is
      refused;
    - there is one row per participant and ``session_id``.

    Parameters
    ----------
    df : pandas.DataFrame
        The table to check. Its columns and their types are
        ``participant_id``, ``session_id`` and ``participants_session_id``
        (``string``), and ``participants_timestamp`` (``datetime64[ns]``).
        ``session_id`` is the session as the canonical tables name it. The
        two ``participants_`` columns hold the ``session_id`` and the
        ``timestamp`` of the row of the participants file that describes it,
        each left empty when the participants file has no such column. The
        order of the columns is not checked, other columns are allowed and
        not checked, and a table that has every column and no rows conforms.

    Returns
    -------
    None
        Nothing is returned when the table conforms.

    Raises
    ------
    riseup.preprocessing.SchemaError
        If a check fails. The first check to fail raises, so a table with
        several problems reports them one call at a time. The message names
        the check and, where rows fail it, says how many; it shows no row and
        no identifier. ``SchemaError`` is a subclass of ``ValueError``.

    See Also
    --------
    - ``riseup.preprocessing.write_canonical_tables``: write the table into a
      dataset folder, after the same check.
    - ``riseup.preprocessing.read_canonical_tables``: read a folder's tables;
      with ``validate=True`` it runs this check on the table it reads.

    Notes
    -----
    A type is compared by the name that pandas gives it, so a near miss is
    refused: text must be pandas' ``string`` type, not ``object``, and a time
    must be held to the nanosecond and without a time zone, as
    ``datetime64[ns]``. Convert a column with
    ``df = df.astype({"session_id": "string"})``.

    The function sees the table alone. Whether it lists the sessions that the
    canonical tables hold, and whether each row points to exactly one row of
    the participants file, takes the whole dataset folder to check: the
    command ``python -m riseup.run.check_tables`` does that.

    Examples
    --------
    No demo dataset holds a ``sessions`` table, so this example makes a small
    one: two sessions of one participant, each described by the participants
    file's row for a visit. pandas holds plain Python text as ``object``, so
    the table is refused at first:

    >>> import pandas as pd
    >>> from riseup.preprocessing import assert_canonical_sessions
    >>> sessions = pd.DataFrame(
    ...     {
    ...         "participant_id": ["sub-001", "sub-001"],
    ...         "session_id": ["ses-01", "ses-02"],
    ...         "participants_session_id": ["visit-1", "visit-2"],
    ...         "participants_timestamp": [pd.NaT, pd.NaT],
    ...     }
    ... )
    >>> assert_canonical_sessions(sessions)
    Traceback (most recent call last):
        ...
    riseup.preprocessing.schema.SchemaError: sessions: wrong dtype(s) -- participant_id: expected 'string', got 'object', …

    With its three text columns converted, it conforms, and the call returns
    nothing and prints nothing:

    >>> text_columns = ["participant_id", "session_id", "participants_session_id"]
    >>> sessions = sessions.astype({column: "string" for column in text_columns})
    >>> assert_canonical_sessions(sessions)
    """
    # What a row says about the store and the participants file (every coverage session listed, each
    # `participants_*` pair naming exactly one participants row) needs both, so it is
    # `tables/sessions.check_sessions`, not this gate.
    table = "sessions"
    _assert_columns_and_dtypes(df, SESSIONS_COLUMNS, SESSIONS_DTYPES, table)
    _assert_identifier(df, PARTICIPANT_ID_COLUMN, table, required=True)
    _assert_identifier(df, SESSION_COLUMN, table, required=True)
    _assert_identifier(df, "participants_session_id", table, required=False)
    _assert_unique_key(df, SESSIONS_KEY, table)


def assert_canonical_participants(df: pd.DataFrame, *, table: str = "participants") -> None:
    """Assert a table conforms to the canonical participants schema.

    The participants table is **long**: one row per ``(participant_id, timestamp)``,
    not one row per participant. A person's clinical status changes over time,
    and this table is the label source ``labeling.py`` joins onto canonical and
    derived rows.

    Unlike the other three gates this one guards an **inbound** contract: the
    table is supplied by the dataset owner, not produced here, and
    ``tables/participants.py`` is what reads the file and calls this. That is
    also why there is no ``source`` check -- see :data:`PARTICIPANT_COLUMNS`.

    Only the core key is checked: with a ``timestamp`` column, a
    ``timestamp`` on every row (a missing one is refused as missing, since a
    row with none cannot be placed in time). A dataset's own clinical and
    demographic columns ride alongside it and are declared per dataset -- fixing those
    definitions here would be a cohort-definition change requiring explicit
    sign-off.

    The one exception is the optional label triple ``label_start``/``label_end``
    /``label_state``, which is checked because ``labeling.py`` reads it and
    because every one of its failure modes is silent: a half-declared span, a
    span with no state, a state with no way to place it in time, a stray time
    component, or two spans overlapping. None of those produces a visible error
    downstream -- they produce *wrong labels*. The half-declared cases are
    refused by :func:`label_mode`, which decides the mode from which columns
    exist; the alignment, ordering and non-overlap checks are
    :func:`_assert_label_spans`.

    Parameters
    ----------
    df : pd.DataFrame
        Candidate participants table.
    table : str, optional
        The name every message gives the table: ``"participants"``, or a label
        file's own name when ``labeling.assert_label_file`` runs this gate on
        one, so a refusal says which file it is about.

    Raises
    ------
    SchemaError
        If any check fails.
    """
    _assert_columns_and_dtypes(df, PARTICIPANT_COLUMNS, PARTICIPANT_DTYPES, table)
    _assert_identifier(df, PARTICIPANT_ID_COLUMN, table, required=True)
    _assert_identifier(df, SESSION_COLUMN, table, required=False)
    # Before the key check, because participants_key is itself extended by the
    # span columns: a half-declared span would otherwise produce a confusing
    # duplicate-key error instead of the real diagnosis. Called for its
    # refusals; the mode it returns is labeling.py's business, not the gate's.
    label_mode(df, table)
    # A `timestamp` is part of the key, so it is filled on every row: refused as missing before the key, which would
    # otherwise read two missing times of one participant as one row twice, and pass one.
    if "timestamp" in df.columns:
        _assert_populated(df, "timestamp", table)
    _assert_unique_key(df, participants_key(df), table)
    assert_label_rows_complete(df, table)
    _assert_label_spans(df, table)
    # Monotonicity is a claim about an ordering, so it can only be made when
    # the study supplied something to order by.
    if "timestamp" in df.columns:
        _assert_monotonic_within_participant(df, "timestamp", table)
