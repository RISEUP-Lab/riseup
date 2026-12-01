"""Canonical epoch table: source-neutral construction, aggregation, wear flags.

``(participant_id, timestamp)``, a regular fixed grid, **one ``epoch_length_s`` per
table** -- two resolutions means two tables, never one with a mixed column.

This module owns the half of epoch construction that is **not** specific to any
one sensor or vendor. ``sensors/accelerometer/epoching.py`` still owns turning a
raw accelerometer signal into 1-60 s epochs, because that is a raw-signal
operation with ENMO/MAD computed inline; what lives here is what every source
needs afterwards, and what the vendor path -- which has no raw signal at all -- needs *instead*:

- :func:`aggregate_epochs` -- re-epoch a finer grid onto a coarser one (e.g.
  60 s to 3600 s), writing ``n_valid_minutes`` as it goes. Downsampling is a
  named, recorded operation, never implicit.
- :func:`wear_from_coverage` -- the vendor path's ``wear_flag``: a coverage
  threshold on ``n_valid_minutes``, not a non-wear algorithm.

Allow-list validation is applied **per function, not per constant**. The three lists live in ``schema.py``:
``epoch_raw_signal()`` validates against ``ALLOWED_RAW_ACC_EPOCH_LENGTHS_S``,
:func:`aggregate_epochs`'s *target* against ``ALLOWED_EPOCH_LENGTHS_S``, and
``assert_canonical_epochs()`` against their union,
``ALLOWED_CANONICAL_EPOCH_LENGTHS_S``. Each producer stays strict about what it
may emit while the canonical table admits anything a legitimate producer can
emit; ``60`` is in both producer lists deliberately, being the only resolution
at which the raw and vendor paths are directly comparable.

ENMO aggregates; MAD does not
-----------------------------
ENMO is a per-sample mean, so a sample-count-weighted mean of epoch means
reconstructs the coarser mean exactly. MAD is a mean absolute deviation about
*each epoch's own mean*, so averaging sixty 60 s MADs gives mean within-minute
variability, not within-hour variability -- a different, smaller quantity
silently sharing a column name. :func:`aggregate_epochs` therefore emits
``mad`` as null at every target resolution and warns when it drops a populated
one. Hourly MAD, if ever wanted, must be recomputed from raw at that
resolution.

Why ``wear_from_coverage`` lives here rather than beside ``detect_wear``
-----------------------------------------------------------------------
``nonwear.py`` lives under ``sensors/accelerometer/``, whose scope is raw
accelerometer signal and whose module-level ``skdh.preprocessing`` import a
vendor adapter has no use for. The source-neutral rule therefore lives here,
where the source-neutral epoch columns are built, and :func:`aggregate_epochs`
is its first caller. Single ownership is preserved by there being exactly one
implementation of each rule and a cross-reference in ``nonwear.py``.

The two claims a ``wear_flag`` can make
---------------------------------------
Accelerometer path: a **physical** claim -- a non-wear algorithm decided the
device was on a body. Vendor path, and any table :func:`aggregate_epochs`
produces: a **data-quality** claim -- enough source-resolution samples were
reported to trust the epoch. Same column, same downstream role, two meanings. ``n_valid_minutes`` travels alongside on every row as
the graded audit trail, so a consumer can re-derive the boolean at another
threshold as a filter rather than a pipeline re-run.
"""

import warnings
from collections.abc import Collection

import numpy as np
import pandas as pd

from riseup.preprocessing import qc, schema
from riseup.preprocessing.schema import (
    ALLOWED_CANONICAL_EPOCH_LENGTHS_S,
    ALLOWED_EPOCH_LENGTHS_S,
    EPOCH_COLUMNS,
    EPOCH_DTYPES,
    assert_canonical_epochs,
)
from riseup.preprocessing.tables.reduce import single_or_none_by_group

SECONDS_PER_MINUTE: float = 60.0

#: Minutes of valid source data an *hour* must carry before it counts as worn.
#: The precedent is the legacy All of Us dataset code's cut-off of
#: 20 (of 60), which nulls ``step_count``/``hr_avg`` below it rather than
#: dropping the row; this package takes the same default.
DEFAULT_MIN_VALID_MINUTES_PER_HOUR: float = 20.0

#: The same threshold expressed resolution-generally, which is how
#: :func:`wear_from_coverage` actually applies it -- "20 minutes" is
#: unsatisfiable at a 60 s epoch and meaningless at a 5 s one, whereas a
#: fraction of the epoch means the same thing at every resolution and still
#: reduces to 20-of-60 at hourly.
DEFAULT_MIN_VALID_FRACTION: float = DEFAULT_MIN_VALID_MINUTES_PER_HOUR / 60.0

#: How :func:`aggregate_epochs` weights the epoch means it averages.
ALLOWED_WEIGHTS: tuple[str, ...] = ("auto", "n_valid_minutes", "equal")

#: Channels averaged as weighted means when re-epoching. Every one is already a
#: per-sample mean (or a per-sample fraction) over its own epoch, so a weighted
#: mean of them is the mean over the coarser bucket -- the property ``mad``
#: deliberately lacks.
_MEAN_CHANNELS: tuple[str, ...] = (
    "enmo",
    "hr_avg",
    "temp_avg",
    "eda_scl_mean",
    "eda_valid_fraction",
    "bvp_quality_mean",
)

#: The mean channels a raw-sensor store's coarser table averages over **worn**
#: source epochs only (``sensors_extraction.extract_canonical_tables`` passes
#: this to :func:`aggregate_epochs`). They describe the body, so a coarser
#: epoch's value is the mean over the minutes the device was on it, which is
#: what the hourly summary of the finer table averages
#: (``tables/daily.hourly_summary``: the signal over the hour's worn epochs);
#: with the coarser ``wear_flag`` at the hour rule's share, a 3600 s table then
#: carries the 60 s table's hourly values.
#:
#: The other three keep the mean over every source epoch: ``temp_avg`` is
#: deliberately not wear-masked at write time (it is body-related only where
#: ``wear_flag`` is ``True``, and reading it so is its consumer's choice), and
#: ``eda_valid_fraction`` and ``bvp_quality_mean`` describe the recording --
#: skin contact and pulse quality -- not the body.
WORN_MEAN_CHANNELS: tuple[str, ...] = ("enmo", "hr_avg", "eda_scl_mean")

#: Channels summed when re-epoching. A count over a longer epoch is the sum of
#: the counts over its parts, and so is a sum of amplitudes.
_SUM_CHANNELS: tuple[str, ...] = ("steps", "eda_scr_count", "eda_scr_amplitude_sum")


def _epoch_minutes(epoch_length_s: int) -> float:
    """Minutes spanned by one epoch of ``epoch_length_s`` seconds."""
    return epoch_length_s / SECONDS_PER_MINUTE


def resolve_wear_threshold_minutes(
    *,
    epoch_length_s: int,
    min_valid_minutes: float | None = None,
    min_valid_fraction: float | None = None,
) -> float:
    """The coverage threshold, in minutes, that :func:`wear_from_coverage` applies.

    Exists so a run can **record** the threshold it used without restating the
    rule that produced it. ``wear_from_coverage`` calls this too, so there is
    one derivation and a recorded value cannot drift from the applied one.

    That matters because the threshold is otherwise invisible after the fact:
    ``wear_flag`` carries the verdict (``True``/``False``/``<NA>``) and not the
    threshold, so a store built under one default and read under another
    would look identical. A driver that writes a QC summary
    should put this number in it.

    Parameters
    ----------
    epoch_length_s : int
        The epochs' resolution, one of
        :data:`~riseup.preprocessing.schema.ALLOWED_CANONICAL_EPOCH_LENGTHS_S`.
    min_valid_minutes : float, optional
        Absolute threshold in minutes. Mutually exclusive with
        ``min_valid_fraction``.
    min_valid_fraction : float, optional
        Threshold as a fraction of the epoch's own length, in ``[0, 1]``.
        When neither is given, :data:`DEFAULT_MIN_VALID_FRACTION` applies.

    Returns
    -------
    float
        Minutes of valid coverage an epoch must carry to count as worn.

    Raises
    ------
    ValueError
        If both thresholds are given, if ``epoch_length_s`` is not an allowed
        canonical resolution, or if ``min_valid_fraction`` is outside ``[0, 1]``.

    Examples
    --------
    >>> resolve_wear_threshold_minutes(epoch_length_s=3600)
    20.0
    >>> resolve_wear_threshold_minutes(epoch_length_s=3600, min_valid_fraction=0.5)
    30.0
    """
    if min_valid_minutes is not None and min_valid_fraction is not None:
        raise ValueError(
            "pass at most one of min_valid_minutes / min_valid_fraction, not both"
        )
    if epoch_length_s not in ALLOWED_CANONICAL_EPOCH_LENGTHS_S:
        raise ValueError(
            f"epoch_length_s must be one of {ALLOWED_CANONICAL_EPOCH_LENGTHS_S}, "
            f"got {epoch_length_s!r}"
        )
    if min_valid_minutes is not None:
        return float(min_valid_minutes)

    fraction = (
        DEFAULT_MIN_VALID_FRACTION if min_valid_fraction is None else float(min_valid_fraction)
    )
    if not 0.0 <= fraction <= 1.0:
        raise ValueError(f"min_valid_fraction must lie in [0, 1], got {fraction!r}")
    return fraction * _epoch_minutes(epoch_length_s)


def wear_from_coverage(
    n_valid_minutes,
    *,
    epoch_length_s: int,
    min_valid_minutes: float | None = None,
    min_valid_fraction: float | None = None,
) -> np.ndarray:
    """Derive ``wear_flag`` from per-epoch coverage, for sources with no raw signal.

    The vendor-path counterpart to
    ``sensors/accelerometer/nonwear.detect_wear``: there is no signal here for
    a non-wear algorithm to operate on, so wear is a **data-quality** claim --
    the vendor reported enough valid source-resolution samples in this epoch to
    trust it.

    ``n_valid_minutes`` must exist or have been derived; it is never invented.
    A source with neither raises rather than falling back to ``wear_flag=True``,
    since an all-worn column is indistinguishable downstream from a genuinely
    well-worn recording.

    **A null coverage value yields ``<NA>``, not ``False``.** Absence of evidence is not evidence of either wear or non-wear,
    and ``wear_flag`` is a nullable ``boolean`` so the column can say so:
    some All of Us participants carry a tracker with no heart-rate
    sensor at all, and their record is undetermined, not unworn. See ``schema.WEAR_FLAG_STATES``.

    A caller that genuinely wants the old behaviour -- "the source's silence
    means no valid data" -- should say so at the call site with an explicit
    ``.fillna(0)`` on the coverage, which is a different and much louder
    statement than a default.

    Parameters
    ----------
    n_valid_minutes : array-like or pandas.Series
        Valid source-resolution minutes contributing to each epoch. Must be
        non-null throughout.
    epoch_length_s : int
        The epochs' resolution, one of
        :data:`~riseup.preprocessing.schema.ALLOWED_CANONICAL_EPOCH_LENGTHS_S`.
        Required -- the threshold is meaningless without it.
    min_valid_minutes : float, optional
        Absolute threshold in minutes. Mutually exclusive with
        ``min_valid_fraction``.
    min_valid_fraction : float, optional
        Threshold as a fraction of the epoch's own length, in ``[0, 1]``.
        Mutually exclusive with ``min_valid_minutes``. When neither is given,
        :data:`DEFAULT_MIN_VALID_FRACTION` applies -- 20 of 60 minutes at
        hourly resolution.

    Returns
    -------
    pandas.arrays.BooleanArray
        Nullable boolean: ``True`` where coverage reaches the threshold,
        ``False`` where it was measured and did not, ``<NA>`` where coverage
        was never measured.

    Raises
    ------
    ValueError
        If ``n_valid_minutes`` is ``None``, if both thresholds are given, if
        ``epoch_length_s`` is not an allowed canonical resolution, or if any
        coverage exceeds the epoch's own length (more valid minutes than the
        epoch contains is structurally impossible, not a plausibility
        judgement, so it is refused rather than flagged).

    Notes
    -----
    A second clause, ``AND NOT (steps == 0 for N consecutive hours)``, is
    deliberately **not** implemented. A sleeping participant legitimately
    produces many consecutive zero-step hours with perfectly valid HR, so
    enabling it without a nocturnal carve-out would mark every night as
    non-wear. That carve-out is an undecided design question, and shipping the
    parameter, even off by default, would imply it had been settled.

    On the vendor path specifically, note that step validity is often *inferred*
    from HR validity rather than measured -- AoU's ``hr_hourly`` carries an
    ``n_valid_minutes``, its ``steps_hourly`` does not. An hour whose device
    logged steps while HR sampling failed therefore has no coverage value and
    reads as ``<NA>`` -- undetermined, not non-wear (the rule above). That is a limitation inherited from the source,
    and it is documented rather than papered over.
    """
    if n_valid_minutes is None:
        raise ValueError(
            "wear_from_coverage requires n_valid_minutes; it cannot be invented. "
            "A source with no native or derivable coverage measure has no wear_flag, "
            "and an all-worn column is indistinguishable from a well-worn recording."
        )
    # Resolved up front rather than just before the comparison, so a caller that
    # needs to *record* the threshold it applied gets the same number from the
    # same derivation -- see `resolve_wear_threshold_minutes`.
    threshold = resolve_wear_threshold_minutes(
        epoch_length_s=epoch_length_s,
        min_valid_minutes=min_valid_minutes,
        min_valid_fraction=min_valid_fraction,
    )

    coverage = pd.Series(n_valid_minutes, dtype="Float64").reset_index(drop=True)
    unmeasured = coverage.isna().to_numpy()
    # NaN, not 0: `flag_out_of_range` treats a missing value as un-checkable
    # rather than out of range, so the plausibility check below skips these
    # rows instead of reading them as a coverage of zero.
    values = coverage.to_numpy(dtype=float, na_value=np.nan)

    epoch_minutes = _epoch_minutes(epoch_length_s)
    implausible = qc.flag_out_of_range(values, 0.0, epoch_minutes)
    if implausible.any():
        raise ValueError(
            f"n_valid_minutes must lie in [0, {epoch_minutes}] for a {epoch_length_s}s "
            f"epoch; found {int(implausible.sum())} value(s) outside it, e.g. "
            f"{values[implausible][0]}"
        )

    # `values >= threshold` is already False at every NaN, so the mask is what
    # promotes those rows from "measured as not worn" to "never measured".
    with np.errstate(invalid="ignore"):
        worn = values >= threshold
    return pd.arrays.BooleanArray(worn, unmeasured)


#: The runners' ``--aggregate-to`` word for "build no coarser table".
NO_AGGREGATE: str = "off"


def validate_aggregation_lengths(source_length_s: int, target_length_s: int) -> None:
    """Check a source/target resolution pair is a legal downsampling step."""
    if target_length_s not in ALLOWED_EPOCH_LENGTHS_S:
        raise ValueError(
            f"target_epoch_length_s must be one of {ALLOWED_EPOCH_LENGTHS_S}, "
            f"got {target_length_s!r}"
        )
    if target_length_s == source_length_s:
        raise ValueError(
            f"target_epoch_length_s equals the source resolution ({source_length_s}s); "
            "aggregation must coarsen. Nothing to do -- use the table as it is."
        )
    if target_length_s < source_length_s:
        raise ValueError(
            f"cannot aggregate {source_length_s}s epochs up to {target_length_s}s: "
            "aggregation only ever coarsens, and a canonical table is never upsampled."
        )
    if target_length_s % source_length_s:
        raise ValueError(
            f"target_epoch_length_s={target_length_s} is not a whole multiple of the "
            f"source resolution {source_length_s}s, so target epochs would straddle "
            "source epochs."
        )


def _contribution_minutes(
    epochs: pd.DataFrame, source_length_s: int, has_coverage: bool
) -> np.ndarray:
    """Valid minutes each source epoch contributes to its target epoch.

    Two branches, and which one applies is a property of the source table:

    - **Coverage measured** (vendor path): ``n_valid_minutes`` as reported.
    - **Coverage not measured** (raw path, where ``epoching.py`` leaves the
      column null because raw samples carry no separate validity measure):
      the epoch's own length where it is worn, zero where it is not. Non-wear
      and gap-filled samples are precisely what is invalid there, and both are
      already ``wear_flag=False``, so this is derived from what the pipeline
      measured rather than invented.
    """
    if has_coverage:
        return epochs["n_valid_minutes"].to_numpy(dtype=float)
    # `fillna(False)` before the cast: `to_numpy(dtype=bool)` RAISES on <NA>,
    # and the conservative reading is the right one here -- an epoch whose wear
    # could not be determined contributes no *known* valid minutes.
    worn = epochs["wear_flag"].fillna(False).to_numpy(dtype=bool)
    return np.where(worn, _epoch_minutes(source_length_s), 0.0)


def _resolve_coverage(epochs: pd.DataFrame) -> bool:
    """Whether ``n_valid_minutes`` is populated table-wide; raise if partly."""
    populated = epochs["n_valid_minutes"].notna()
    if populated.all():
        return True
    if not populated.any():
        return False
    raise ValueError(
        f"n_valid_minutes is populated on {int(populated.sum())} of {len(epochs)} rows. "
        "Aggregation needs one rule for the whole table -- a mixed column would weight "
        "some target epochs by measured coverage and others by epoch count, under one "
        "column name. Fill or clear it before calling."
    )


def _weighted_mean(
    values: np.ndarray, weights: np.ndarray, codes: np.ndarray, n_groups: int
) -> np.ndarray:
    """Per-group weighted mean, ignoring null values; all-null groups give NaN."""
    present = ~np.isnan(values)
    numerator = np.bincount(
        codes[present], weights=(values[present] * weights[present]), minlength=n_groups
    )
    denominator = np.bincount(codes[present], weights=weights[present], minlength=n_groups)
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(denominator > 0, numerator / denominator, np.nan)


def aggregate_epochs(
    epochs: pd.DataFrame,
    *,
    target_epoch_length_s: int,
    worn_only_means: Collection[str],
    weights: str = "auto",
    min_valid_minutes: float | None = None,
    min_valid_fraction: float | None = None,
) -> pd.DataFrame:
    """Re-epoch a canonical epoch table onto a coarser grid.

    Downsampling is a **named, recorded operation**:
    it never happens implicitly, it writes ``n_valid_minutes`` while it runs,
    and it re-derives ``wear_flag`` from that coverage via
    :func:`wear_from_coverage` -- so a target epoch built from a half-worn hour
    says so on the row rather than inheriting an all-or-nothing flag from the
    finer grid.

    Target epochs are clock-aligned by flooring (3600 s starts on the hour,
    1800 s on the half hour). A target epoch that only part of the source grid
    reaches -- at the start or end of a recording, or across a gap -- is kept,
    not dropped and not padded: its ``n_valid_minutes`` records the shortfall.
    Target epochs with no source epochs at all produce no row, consistent with
    "no data, no row" everywhere else in this package.

    Parameters
    ----------
    epochs : pd.DataFrame
        A canonical epoch table -- must pass ``schema.assert_canonical_epochs``.
        May hold several participants; must hold a single ``source``, since
        pooling two provenances into one epoch would average values that are
        only comparable within a ``(source, epoch_length_s, signal)``
        combination.
    target_epoch_length_s : int
        The coarser resolution to produce, one of
        :data:`~riseup.preprocessing.schema.ALLOWED_EPOCH_LENGTHS_S`. Must be a
        whole multiple of the source resolution, and strictly coarser.
    worn_only_means : collection of str
        The mean channels averaged over **worn** source epochs only
        (``wear_flag`` ``True``; ``False`` and ``<NA>`` leave both the
        numerator and the denominator); every other mean channel is averaged
        over all its source epochs. **Required, no default**: it decides what
        the coarser column is a mean *of*. A raw-sensor store passes
        :data:`WORN_MEAN_CHANNELS`; an empty collection averages every mean
        channel over every source epoch. Each name must be a mean channel.
    weights : {"auto", "n_valid_minutes", "equal"}, optional
        How the mean channels are weighted. ``"auto"`` (default) weights by
        ``n_valid_minutes`` when the source table populates it -- there it *is*
        the sample count, so the coarser mean is reconstructed exactly -- and
        weights source epochs equally when it does not, which is exact on a
        fixed grid where every source epoch spans the same duration.
    min_valid_minutes, min_valid_fraction : float, optional
        The target ``wear_flag``'s coverage threshold, passed to
        :func:`wear_from_coverage`: in minutes, or as a fraction of the target
        epoch. **Exactly one is required** -- the threshold decides which
        coarser epochs count as worn, and a default would be a threshold the
        store does not record. The raw-sensor stores pass the build's
        ``min_wear_fraction_per_hour`` as ``min_valid_fraction``, so the
        coarser flag is the hour rule of ``tables/daily.hourly_summary`` and
        the build record (``wearables/_BUILD.json``) holds it.

    Returns
    -------
    pd.DataFrame
        A canonical epoch table at ``target_epoch_length_s``, sorted by
        ``(participant_id, timestamp)``. Empty in, empty out.

    Raises
    ------
    ValueError
        If the input is not canonical, holds more than one ``source``, the
        source/target resolution pair is not a legal downsampling step,
        ``worn_only_means`` names a column that is not a mean channel, or the
        threshold is missing or given twice.

    Warns
    -----
    UserWarning
        If the source table carries a populated ``mad``, which is dropped --
        see the module docstring. Nothing else is dropped silently.

    Notes
    -----
    Channel by channel:

    ``eda_scr_count``, ``eda_scr_amplitude_sum``
        Summed, like ``steps``: an SCR is attributed to the epoch its peak
        falls in, so the responses in a coarser bucket are exactly the
        responses in its parts, counted once each. Null-only buckets stay null
        rather than becoming ``0.0`` -- "this modality did not cover this
        epoch" is not "no response happened here".

    ``enmo``, ``hr_avg``, ``temp_avg``, ``eda_scl_mean``, ``eda_valid_fraction``, ``bvp_quality_mean``
        Weighted mean, skipping nulls: each source value is already a mean (or
        a per-sample fraction) over that epoch's own samples, so a weighted
        mean of them is the mean over the coarser bucket's samples -- the
        property ``mad`` lacks. A channel in ``worn_only_means`` is averaged
        over the worn source epochs alone, so its coarser value is the mean
        over the minutes the device was on the body and is null where none
        was; the epoch tables themselves report every channel unconditionally,
        and the choice is made here, once, by the caller. (The weights are
        accelerometer coverage rather than each channel's own -- immaterial
        for a slowly varying channel, and it bites slightly harder for
        ``eda_valid_fraction``, whose coarser value is weighted by how much
        *accelerometer* each part had, not how much EDA; immaterial while the
        two streams cover the same deployment, which is what
        ``epochs_unmatched`` in the QC report exists to check. The
        alternative would be a coverage column per channel, which this schema
        deliberately does not carry.) A target epoch whose weights all come
        out zero -- by the worn mask, or under ``weights="n_valid_minutes"``
        or ``"auto"`` on a table that populates ``n_valid_minutes``, where
        zero coverage means the source itself reported nothing valid -- gives
        null rather than a value averaged over evidence the source disclaimed.
    ``steps``
        Summed. Null where no source epoch reported any, never ``0`` -- an
        unreported hour is unknown, not an hour of no walking.
    ``mad``
        Always null. See the module docstring.
    ``n_valid_minutes``
        Summed contribution minutes, rounded to whole minutes.
    ``wear_flag``
        :func:`wear_from_coverage` over that rounded coverage, at the given
        threshold. Rounding comes first, so from a source finer than 60 s a
        coverage within half a minute of the threshold can round across it;
        no store is built finer than 60 s today.
    ``sleep_stage``
        Always null. A modal sleep stage over an hour is a different quantity
        from an epoch's stage, and per-night sleep is the ``intervals`` table's
        job, not a denormalised epoch column. (``tso_detected`` used to be
        aggregated here as ``any`` over the contributing epochs; the column
        left the epoch table for the same reason.)
    """
    assert_canonical_epochs(epochs)

    if weights not in ALLOWED_WEIGHTS:
        raise ValueError(f"weights must be one of {ALLOWED_WEIGHTS}, got {weights!r}")
    if isinstance(worn_only_means, str):
        raise ValueError(
            f"worn_only_means must be a collection of column names, got the string {worn_only_means!r}"
        )
    worn_only = frozenset(worn_only_means)
    unknown = sorted(worn_only - set(_MEAN_CHANNELS))
    if unknown:
        raise ValueError(
            f"worn_only_means names {unknown}, which are not mean channels; it may name only "
            f"{list(_MEAN_CHANNELS)}"
        )
    if min_valid_minutes is None and min_valid_fraction is None:
        raise ValueError(
            "aggregate_epochs needs the coarser wear_flag's threshold: pass min_valid_fraction "
            "(the raw-sensor stores pass the build's min_wear_fraction_per_hour) or "
            "min_valid_minutes. There is no default, because a defaulted threshold is one the "
            "store does not record."
        )
    if target_epoch_length_s not in ALLOWED_EPOCH_LENGTHS_S:
        raise ValueError(
            f"target_epoch_length_s must be one of {ALLOWED_EPOCH_LENGTHS_S}, "
            f"got {target_epoch_length_s!r}"
        )

    if epochs.empty:
        return pd.DataFrame(columns=EPOCH_COLUMNS).astype(EPOCH_DTYPES)

    sources = epochs["source"].unique()
    if len(sources) != 1:
        raise ValueError(
            f"epochs must carry a single source, got {sorted(str(s) for s in sources)}. "
            "Provenance travels on the row: two sources are two tables to aggregate "
            "separately."
        )

    source_length_s = int(epochs["epoch_length_s"].iloc[0])
    validate_aggregation_lengths(source_length_s, target_epoch_length_s)

    for column in schema.NON_AGGREGABLE_SIGNALS:
        if epochs[column].notna().any():
            warnings.warn(
                f"dropping a populated {column!r} column: it is a deviation about each "
                f"epoch's own mean, so averaging {source_length_s}s values would report "
                f"within-{source_length_s}s variability under a {target_epoch_length_s}s "
                "label. Recompute it from raw at the target resolution if it is wanted.",
                UserWarning,
                stacklevel=2,
            )

    has_coverage = _resolve_coverage(epochs)
    if weights == "n_valid_minutes" and not has_coverage:
        raise ValueError(
            "weights='n_valid_minutes' but the table's n_valid_minutes is empty. "
            "Use weights='equal' (exact on a fixed grid) or populate the column."
        )

    frame = epochs.sort_values(["participant_id", "timestamp"], kind="stable").reset_index(drop=True)
    bucket = frame["timestamp"].dt.floor(f"{target_epoch_length_s}s")

    grouped = frame.groupby([frame["participant_id"], bucket], sort=True)
    codes = grouped.ngroup().to_numpy()
    groups = grouped.size().reset_index()[["participant_id", "timestamp"]]
    n_groups = len(groups)

    contribution = _contribution_minutes(frame, source_length_s, has_coverage)
    if weights == "equal" or (weights == "auto" and not has_coverage):
        mean_weights = np.ones(len(frame), dtype=float)
    else:
        mean_weights = frame["n_valid_minutes"].to_numpy(dtype=float)
    # Worn means wear_flag True; False and <NA> both leave the worn-only means,
    # as they leave the hourly summary's signal mean (tables/daily.hourly_summary).
    worn_weights = mean_weights * frame["wear_flag"].fillna(False).to_numpy(dtype=bool)

    out = groups.copy()
    # Reduced, never carried: a coarser bucket can span the boundary between
    # two deployments, and <NA> is the honest answer there rather than
    # whichever session happened to be first in the bucket. Registered here
    # explicitly because the rebuild below indexes EPOCH_COLUMNS -- a channel
    # in neither _MEAN_CHANNELS nor _SUM_CHANNELS and not assigned here raises
    # KeyError, which is the loud failure this package wants over a silent drop.
    out[schema.SESSION_COLUMN] = single_or_none_by_group(
        frame[schema.SESSION_COLUMN], codes, n_groups
    ).to_numpy()
    out["epoch_length_s"] = target_epoch_length_s

    for column in _MEAN_CHANNELS:
        out[column] = _weighted_mean(
            frame[column].to_numpy(dtype=float),
            worn_weights if column in worn_only else mean_weights,
            codes,
            n_groups,
        )
    for column in _SUM_CHANNELS:
        values = frame[column].to_numpy(dtype=float)
        present = ~np.isnan(values)
        totals = np.bincount(codes[present], weights=values[present], minlength=n_groups)
        any_present = np.bincount(codes[present], minlength=n_groups) > 0
        out[column] = np.where(any_present, totals, np.nan)

    # MAD never aggregates -- see the module docstring (schema.NON_AGGREGABLE_SIGNALS).
    for column in schema.NON_AGGREGABLE_SIGNALS:
        out[column] = np.nan

    valid_minutes = np.bincount(codes, weights=contribution, minlength=n_groups)
    out["n_valid_minutes"] = pd.array(np.rint(valid_minutes).astype("int64"), dtype="Int64")
    out["wear_flag"] = wear_from_coverage(
        out["n_valid_minutes"],
        epoch_length_s=target_epoch_length_s,
        min_valid_minutes=min_valid_minutes,
        min_valid_fraction=min_valid_fraction,
    )

    out["sleep_stage"] = pd.NA
    out["source"] = sources[0]

    # Rebuilt from a dict rather than reindexed so the column Index carries the
    # same dtype as every other producer's, which is what makes a parquet
    # round-trip compare equal frame-for-frame.
    return pd.DataFrame({column: out[column] for column in EPOCH_COLUMNS}).astype(EPOCH_DTYPES)
