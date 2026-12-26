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
one (:class:`NotAggregatedWarning`; a build says it once, ``io/batch_run``).
Hourly MAD, if ever wanted, must be recomputed from raw at that resolution.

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

import numbers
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
from riseup.preprocessing.sensors.checks import check_share
from riseup.preprocessing.tables.reduce import single_or_none_by_group

SECONDS_PER_MINUTE: float = 60.0


class NotAggregatedWarning(UserWarning):
    """:func:`aggregate_epochs` left out a column that held values, because no average of it describes a longer epoch
    (``schema.NON_AGGREGABLE_SIGNALS``). A category of its own, so that a command whose defaults cause it says it once
    in its own words (``io/batch_run``) and any other caller is warned."""


#: Minutes of valid source data an *hour* must carry before it counts as worn.
#: The precedent is an earlier loader of hourly wristband data, whose cut-off of
#: 20 (of 60) nulls ``step_count``/``hr_avg`` below it rather than dropping the
#: row; this package takes the same default.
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


def check_min_valid_fraction(fraction: float, *, name: str = "min_valid_fraction") -> float:
    """Refuse a share of an epoch, or of an hour, that is not a number from 0 to 1.

    The one definition of the rule for a wear threshold given as a share:
    :func:`resolve_wear_threshold_minutes` applies it to ``min_valid_fraction``,
    and the functions that take the hour rule's ``min_wear_fraction_per_hour``
    (``tables/daily.build_daily_table``, ``compute_daily_validity``,
    ``sensors_extraction.extract_canonical_tables``) call it before any work.
    A share above 1 makes nothing count, and one below 0 makes everything
    count, an hour with no data included.

    What a share is, and how a value that is not one is refused, is
    ``sensors.checks.check_share``'s, the one definition every share setting
    uses: a number ``float()`` reads (a NumPy number or array of one value and
    a ``decimal.Decimal`` included), never text, even text ``float()`` would
    read (``"0.5"``), and never ``True`` or ``False``, which ``float()`` would
    read as 1 and 0, a share at which every hour, or none, counts.

    Parameters
    ----------
    fraction : float
        The share to check.
    name : str, default "min_valid_fraction"
        The setting's name, as the message gives it.

    Returns
    -------
    float
        ``fraction`` as a float.

    Raises
    ------
    TypeError
        If ``fraction`` is not a number (text, ``None``, ``pandas.NA``), or is
        ``True`` or ``False``. The message names the setting and the value.
    ValueError
        If ``fraction`` is below 0, above 1 or NaN. The message names the
        setting and the value.
    """
    return check_share(name, fraction)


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
        Absolute threshold in minutes, from 0 to the epoch's own length in
        minutes. Mutually exclusive with ``min_valid_fraction``.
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
        canonical resolution, if ``min_valid_minutes`` is outside 0 to the
        epoch's length in minutes, or if ``min_valid_fraction`` is outside
        ``[0, 1]`` (:func:`check_min_valid_fraction`). 0 is allowed for both:
        every epoch with a coverage value then counts as worn.
    TypeError
        If ``min_valid_fraction`` is not a number, text such as ``"0.5"``
        included, or is ``True`` or ``False`` (:func:`check_min_valid_fraction`).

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
        minutes = float(min_valid_minutes)
        epoch_minutes = _epoch_minutes(epoch_length_s)
        # The same bound as a fraction's 0 to 1, in minutes: above the epoch's length no epoch could count
        # as worn, and below 0 every epoch with a coverage value would. `not a <= x <= b` refuses NaN too.
        if not 0.0 <= minutes <= epoch_minutes:
            raise ValueError(
                f"min_valid_minutes must lie in [0, {epoch_minutes:g}] for a {epoch_length_s} s epoch, "
                f"got {min_valid_minutes!r}: an epoch holds at most {epoch_minutes:g} minutes of data"
            )
        return minutes

    fraction = check_min_valid_fraction(
        DEFAULT_MIN_VALID_FRACTION if min_valid_fraction is None else min_valid_fraction
    )
    return fraction * _epoch_minutes(epoch_length_s)


def wear_from_coverage(
    n_valid_minutes,
    *,
    epoch_length_s: int,
    min_valid_minutes: float | None = None,
    min_valid_fraction: float | None = None,
) -> pd.arrays.BooleanArray:
    """Decide from each epoch's minutes of valid data whether it counts as worn.

    A research-grade device hands over its raw signal, and RISE UP detects from
    movement whether it was on the body. A consumer device usually hands over
    values already summarised into epochs (an *epoch* is the fixed slice of
    time, such as an hour, that one row summarises), so there is no signal to
    detect wear from. What such a source can report is each epoch's *coverage*:
    the minutes of the epoch in which its sensor returned a valid reading, held
    in the ``n_valid_minutes`` column of the ``epochs`` table. This function is
    the *wear rule* for such data: an epoch counts as worn when its coverage
    reaches a threshold, and the result is what the table holds as
    ``wear_flag``.

    Use it to see how ``wear_flag`` would change under another threshold
    without building the tables again, or to set ``wear_flag`` on epochs you
    bring yourself. ``riseup.preprocessing.aggregate_epochs`` applies the same
    rule to the longer epochs it builds.

    Parameters
    ----------
    n_valid_minutes : pandas.Series or numpy.ndarray or list
        Each epoch's coverage in minutes, as a pandas Series, a list or a
        NumPy array: a number from 0 to the epoch's length, or a missing value
        (``None``, ``NaN`` or ``<NA>``) where the source reported no coverage
        for the epoch. A missing value gives ``<NA>`` in the result, never
        ``False``. The index of a Series is ignored: the result follows the
        order of the values.
    epoch_length_s : int
        The length of the epochs in seconds: one of 1, 5, 10, 15, 30, 60, 300,
        900, 1800 and 3600. It sets the largest coverage an epoch can have,
        and it turns ``min_valid_fraction`` into minutes.
    min_valid_minutes : float, optional
        The threshold in minutes: an epoch is worn when its coverage is at
        least this. It must lie from 0 to the epoch's length in minutes, 60
        for an hourly epoch: 0 marks every epoch that has a coverage value as
        worn, and a value longer than the epoch could mark none. Give either
        this or ``min_valid_fraction``, not both.
    min_valid_fraction : float, optional
        The threshold as a share of the epoch's length, from 0 to 1: 0.5 asks
        for 30 minutes of an hourly epoch, and for 30 seconds of a minute
        epoch. When neither threshold is given, the share is one third: 20 of
        the 60 minutes of an hourly epoch.

    Returns
    -------
    pandas.arrays.BooleanArray
        One value per epoch, in the order given: ``True`` where the coverage
        reaches the threshold, ``False`` where it is below it, and ``<NA>``
        where the coverage is missing. Assigned to a DataFrame column, it has
        the ``boolean`` type the ``epochs`` table declares for ``wear_flag``.

    Raises
    ------
    ValueError
        If ``n_valid_minutes`` is ``None``; if both thresholds are given; if
        ``epoch_length_s`` is not one of the lengths above; if
        ``min_valid_minutes`` is outside 0 to the epoch's length in minutes,
        or ``min_valid_fraction`` outside 0 to 1, which are checked before
        the coverage is read; or if a coverage value is negative or longer
        than the epoch.
    TypeError
        If ``min_valid_fraction`` is not a number, text such as ``"0.5"``
        included, or is ``True`` or ``False`` (:func:`check_min_valid_fraction`),
        checked before the coverage is read.

    See Also
    --------
    - ``riseup.preprocessing.aggregate_epochs``: builds longer epochs, and
      sets their ``wear_flag`` with this rule.
    - ``riseup.preprocessing.build_daily_table``: counts each day's wear time
      and valid hours from ``wear_flag``.

    Notes
    -----
    ``wear_flag`` has three states, and this function keeps them apart: worn
    (``True``), not worn (``False``) and undetermined (``<NA>``). A tracker with
    no heart-rate sensor reports no heart-rate coverage at all, so its epochs
    come out undetermined, not unworn: the person may have worn it every day.
    If a missing coverage value does mean, for your source, that nothing valid
    was recorded, say so in the call by filling the missing values with 0
    first (``n_valid_minutes.fillna(0)``).

    The flag this rule gives says that the epoch holds enough valid data. It
    does not say that a non-wear method found the device on the body, which is
    what the flag means for a research-grade device. The two meanings share
    one column; the ``source`` column, which names each row's study and
    device, keeps them apart.

    The default threshold of one third is RISE UP's own choice. Report the
    threshold you use.

    *Coverage* here means an epoch's minutes of valid data. It is not the
    canonical ``coverage`` table, which records the days that each session's
    epochs span.

    Examples
    --------
    Five hourly epochs at the default threshold of 20 minutes. The last one has
    no coverage value, so its wear is undetermined:

    >>> from riseup.preprocessing import wear_from_coverage
    >>> wear_from_coverage([0, 19, 20, 60, None], epoch_length_s=3600)
    <BooleanArray>
    [False, False, True, True, <NA>]
    Length: 5, dtype: boolean

    The same rule asking for half of each hour:

    >>> wear_from_coverage([0, 29, 30, 60], epoch_length_s=3600, min_valid_fraction=0.5)
    <BooleanArray>
    [False, False, True, True]
    Length: 4, dtype: boolean

    The next examples use a demo dataset of four invented people, each wearing
    a consumer tracker for about 24 weeks. Make it first, in a terminal:

    ```bash
    python -m riseup.run.demo --data-root riseup-demo-longitudinal --kind longitudinal --participants 4
    ```

    Its hourly epochs hold each hour's heart-rate coverage, and a ``wear_flag``
    set at the default threshold. One evening of ``demo-003``:

    >>> from riseup.preprocessing import read_canonical_tables
    >>> epochs = read_canonical_tables("riseup-demo-longitudinal", tables=["epochs"])["epochs"]
    >>> person = epochs[epochs["participant_id"] == "demo-003"].reset_index(drop=True)
    >>> person.loc[115:119, ["timestamp", "hr_avg", "n_valid_minutes", "wear_flag"]]
                  timestamp  hr_avg  n_valid_minutes  wear_flag
    115 2025-01-19 19:00:00   73.35               58       True
    116 2025-01-19 20:00:00   72.52               29       True
    117 2025-01-19 21:00:00   85.98               13      False
    118 2025-01-19 22:00:00   86.03               53       True
    119 2025-01-19 23:00:00     NaN                0      False

    Asking for half of each hour turns the hour with 29 minutes to not worn,
    and over the whole recording 31 fewer hours count as worn:

    >>> stricter = wear_from_coverage(
    ...     person["n_valid_minutes"], epoch_length_s=3600, min_valid_fraction=0.5
    ... )
    >>> stricter[115:120]
    <BooleanArray>
    [True, False, False, True, False]
    Length: 5, dtype: boolean
    >>> int(person["wear_flag"].sum()), int(stricter.sum())
    (2846, 2815)

    ``demo-001`` wears a tracker with no heart-rate sensor. None of its hours
    has a coverage value, so every one is undetermined:

    >>> no_sensor = epochs.loc[epochs["participant_id"] == "demo-001", "n_valid_minutes"]
    >>> wear = wear_from_coverage(no_sensor, epoch_length_s=3600)
    >>> len(wear), int(wear.isna().sum())
    (4015, 4015)
    """
    # A second clause, "and not zero steps for N consecutive hours", is not
    # implemented, on purpose. A sleeping person produces many consecutive
    # zero-step hours with valid heart rate, so without a carve-out for the
    # night it would mark every night as non-wear. That carve-out is an open
    # design question, and offering the parameter, even off by default, would
    # imply it had been settled.
    #
    # A source may report coverage for one sensor only (heart rate, say) and
    # none for another (steps). An hour in which steps were logged while the
    # heart-rate sampling failed then has no coverage value and reads <NA>:
    # undetermined, not non-wear. That limit comes with the source.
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


def aggregate_seconds(value: str | int | None) -> int | None:
    """An ``--aggregate-to`` value, as a runner takes it or a build record holds it, in seconds. **Pure.**

    ``None`` for :data:`NO_AGGREGATE` (and for ``None``, which a record may hold): the build writes no coarser
    table. A whole number, or a text of one, is that many seconds.

    Raises
    ------
    ValueError
        A value that is neither: a number that is not whole (``3600.5``, ``NaN``), a text that is not a whole
        number, a ``bool``, or anything else.
    """
    if value is None or value == NO_AGGREGATE:
        return None
    if isinstance(value, str):
        return int(value)
    if isinstance(value, numbers.Integral) and not isinstance(value, bool):
        return int(value)
    if isinstance(value, numbers.Real) and not isinstance(value, bool) and float(value).is_integer():
        return int(value)
    raise ValueError(f"an --aggregate-to value is {NO_AGGREGATE!r} or a whole number of seconds, got {value!r}")


def validate_aggregation_lengths(
    source_length_s: int, target_length_s: int, *, name: str = "target_epoch_length_s"
) -> None:
    """Check a source/target resolution pair is a legal downsampling step.

    ``name`` is the target's setting as the caller takes it, for the message:
    :func:`aggregate_epochs`' ``target_epoch_length_s`` by default, and
    ``aggregate_to`` where ``sensors_extraction.extract_canonical_tables``
    checks its own before any recording is read.
    """
    if target_length_s not in ALLOWED_EPOCH_LENGTHS_S:
        raise ValueError(
            f"{name} must be one of {ALLOWED_EPOCH_LENGTHS_S}, "
            f"got {target_length_s!r}"
        )
    if target_length_s == source_length_s:
        raise ValueError(
            f"{name} equals the source resolution ({source_length_s}s); "
            "aggregation must coarsen. Nothing to do -- use the table as it is."
        )
    if target_length_s < source_length_s:
        raise ValueError(
            f"cannot aggregate {source_length_s}s epochs up to {target_length_s}s: "
            "aggregation only ever coarsens, and a canonical table is never upsampled."
        )
    if target_length_s % source_length_s:
        raise ValueError(
            f"{name}={target_length_s} is not a whole multiple of the "
            f"source resolution {source_length_s}s, so target epochs would straddle "
            "source epochs."
        )


def _contribution_minutes(
    epochs: pd.DataFrame, source_length_s: int, has_coverage: bool
) -> np.ndarray:
    """Valid minutes each source epoch contributes to its target epoch; NaN where unknown.

    Two branches, and which one applies is a property of the source table:

    - **Coverage measured** (vendor path): ``n_valid_minutes`` as reported, and
      NaN on a row whose coverage is unknown (``n_valid_minutes`` and
      ``wear_flag`` both ``<NA>``; :func:`_resolve_coverage`).
    - **Coverage not measured** (raw path, where ``epoching.py`` leaves the
      column null because raw samples carry no separate validity measure):
      the epoch's own length where it is worn, zero where it is not. Non-wear
      and gap-filled samples are precisely what is invalid there, and both are
      already ``wear_flag=False``, so this is derived from what the pipeline
      measured rather than invented. NaN where ``wear_flag`` is ``<NA>``: an
      epoch whose wear could not be determined contributes no *known* minutes,
      worn or not.

    A NaN adds nothing to its target epoch's sum. A target epoch whose every
    contribution is NaN has no known coverage at all, and :func:`aggregate_epochs`
    gives it ``<NA>`` rather than 0 (missing is not zero).
    """
    if has_coverage:
        return epochs["n_valid_minutes"].to_numpy(dtype=float, na_value=np.nan)
    wear = epochs["wear_flag"]
    # `fillna(False)` before the cast: `to_numpy(dtype=bool)` RAISES on <NA>; the
    # <NA> rows are then set apart as unknown.
    worn = wear.fillna(False).to_numpy(dtype=bool)
    return np.where(wear.isna().to_numpy(), np.nan, np.where(worn, _epoch_minutes(source_length_s), 0.0))


def _resolve_coverage(epochs: pd.DataFrame) -> bool:
    """Whether ``n_valid_minutes`` is populated, rows of unknown coverage aside; raise if partly.

    A row whose ``n_valid_minutes`` and ``wear_flag`` are both ``<NA>`` is an epoch
    of unknown coverage -- what :func:`aggregate_epochs` itself writes where every
    source epoch's wear was unknown -- and is left out of the question: it
    contributes no known minutes under either rule. So a table this function
    wrote can be aggregated again (minutes to 15 minutes to hours).
    """
    populated = epochs["n_valid_minutes"].notna()
    if not populated.any():
        return False
    unknown = ~populated & epochs["wear_flag"].isna()
    if (populated | unknown).all():
        return True
    raise ValueError(
        f"n_valid_minutes is populated on {int(populated.sum())} of {len(epochs)} rows, and missing "
        f"on {int((~populated & ~unknown).sum())} whose wear_flag is set. "
        "Aggregation needs one rule for the whole table -- a mixed column would weight "
        "some target epochs by measured coverage and others by epoch count, under one "
        "column name. Fill or clear it before calling (a row missing both n_valid_minutes "
        "and wear_flag is read as coverage unknown)."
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
    """Aggregate an epoch table to longer epochs.

    An *epoch* is the fixed slice of time that one row of the ``epochs`` table
    summarises, and a table has one epoch length. This function takes a table
    of shorter epochs (minutes, say) and returns it at a longer epoch length
    (hours): averages are averaged, counts are summed, and each new epoch
    records how many of its minutes held valid data and whether it counts as
    worn.

    The commands that process raw recordings already write an hourly table
    beside the minute one (their ``--aggregate-to`` option), by calling this
    function. Call it yourself for another length, such as 15 minutes, for
    another wear threshold, or to choose which columns are averaged over worn
    time only.

    The new epochs are aligned to the clock: hourly epochs start on the hour,
    15-minute epochs on the quarter hour. A new epoch that the shorter epochs
    cover only in part, as at the start or the end of a recording, is kept,
    and its ``n_valid_minutes`` says how much valid data it holds. A new epoch
    with no shorter epoch in it gets no row.

    Parameters
    ----------
    epochs : pandas.DataFrame
        A canonical ``epochs`` table of one epoch length and one ``source``
        (the column that names each row's study and device), for one
        participant or several. It must pass the check of
        ``riseup.preprocessing.assert_canonical_epochs``.
    target_epoch_length_s : int
        The new epoch length in seconds: one of 60, 300, 900, 1800 and 3600.
        It must be longer than the table's epoch length.
    worn_only_means : collection of str
        Which of the averaged columns are averaged over worn time only.
        Required: there is no default. The averaged columns are ``enmo``,
        ``hr_avg``, ``temp_avg``, ``eda_scl_mean``, ``eda_valid_fraction`` and
        ``bvp_quality_mean``. A column named here is averaged over the shorter
        epochs whose ``wear_flag`` is ``True``, and is missing where there is
        none; a column not named is averaged over every shorter epoch that has
        a value. An empty list averages every column over every epoch. The
        commands pass ``["enmo", "hr_avg", "eda_scl_mean"]``: movement, pulse
        rate and skin conductance describe the person only while the device
        is worn.
    weights : str, default "auto"
        How much each shorter epoch counts in an average: ``"equal"``,
        ``"n_valid_minutes"`` or ``"auto"``. ``"equal"`` counts every epoch
        the same, which is right when each stands for the same amount of
        data, as in a table built from a raw recording.
        ``"n_valid_minutes"`` counts each epoch in proportion to its
        ``n_valid_minutes``, for a table whose epochs hold different amounts
        of valid data; an epoch with no valid minutes, or of unknown coverage
        (see Returns), then counts for nothing.
        ``"auto"`` uses ``"n_valid_minutes"`` when the table fills that column
        and ``"equal"`` when the column is empty. One set of weights serves
        every averaged column.
    min_valid_minutes : float, optional
        The wear threshold of the new epochs, in minutes: a new epoch counts
        as worn when its ``n_valid_minutes`` is at least this. It must lie
        from 0 to the new epoch's length in minutes. One of this and
        ``min_valid_fraction`` is required, and giving both is an error.
    min_valid_fraction : float, optional
        The same threshold as a share of the new epoch's length, from 0 to 1.
        The commands pass their ``--min-wear-fraction-per-hour`` option, 0.5
        by default: an hour then counts as worn when at least 30 of its
        minutes were.

    Returns
    -------
    pandas.DataFrame
        A canonical ``epochs`` table at the new epoch length, with the
        canonical columns and their types (any other column of the input is
        left out: see Notes): one row per participant and new epoch, sorted
        by participant and time. An empty table gives an empty table (see
        Raises for the checks that it skips). Its columns:

        - ``participant_id``, ``source``: as in the input.
        - ``session_id``: the session that the new epoch's shorter epochs
          share (a *session* is one deployment of a device on a participant);
          ``<NA>`` where they come from more than one session, or name none.
        - ``timestamp``: the start of the new epoch.
        - ``epoch_length_s``: ``target_epoch_length_s``.
        - ``enmo``, ``hr_avg``, ``temp_avg``, ``eda_scl_mean``,
          ``eda_valid_fraction``, ``bvp_quality_mean``: the weighted mean of
          the shorter epochs' values, as ``worn_only_means`` and ``weights``
          set it. Missing values are skipped, and the mean is missing where
          nothing is left to average.
        - ``steps``, ``eda_scr_count``, ``eda_scr_amplitude_sum``: the sum of
          the shorter epochs' values, worn or not. Missing, never 0, where no
          shorter epoch has a value.
        - ``mad``: always missing (see Notes).
        - ``n_valid_minutes``: the minutes of valid data in the new epoch, as
          a whole number. Where the input fills ``n_valid_minutes``, it is
          their sum. Where the input leaves the column empty, as a table built
          from a raw recording does, it is the time of the shorter epochs
          whose ``wear_flag`` is ``True``: the minutes worn. In both cases a
          shorter epoch of unknown coverage adds nothing: where the column is
          empty, one whose ``wear_flag`` is ``<NA>``; where it is filled, one
          whose ``n_valid_minutes`` and ``wear_flag`` are both ``<NA>``. Where
          every shorter epoch's coverage is unknown, ``n_valid_minutes`` is
          ``<NA>``: unknown, not 0.
        - ``wear_flag``: ``True`` where ``n_valid_minutes`` reaches the
          threshold, ``False`` where it falls short, and ``<NA>`` where
          ``n_valid_minutes`` is ``<NA>``.
        - ``sleep_stage``: always missing. Sleep is scored in the shorter
          epochs, and each night is summarised in the ``intervals`` table.

    Raises
    ------
    riseup.preprocessing.SchemaError
        If ``epochs`` is not a canonical epoch table. It is a subclass of
        ``ValueError``.
    ValueError
        On any table, before the aggregation: if ``target_epoch_length_s`` is
        not one of the lengths above; if neither threshold is given, or both
        are; if ``min_valid_minutes`` is outside 0 to the new epoch's length
        in minutes, or ``min_valid_fraction`` outside 0 to 1; if
        ``worn_only_means`` is a single string, or names a column that is not
        one of the averaged columns; or if ``weights`` is not one of its three
        values.

        Only on a table that has rows, because an empty table is returned
        before these are checked: if ``target_epoch_length_s`` is not longer
        than the table's epoch length; if ``weights="n_valid_minutes"`` and
        the table's ``n_valid_minutes`` is empty; if ``n_valid_minutes`` is
        filled on some rows and missing on others whose ``wear_flag`` is set;
        or if the table holds more than one ``source``.
    TypeError
        On any table, before the aggregation: if ``min_valid_fraction`` is not
        a number, text such as ``"0.5"`` included, or is ``True`` or ``False``
        (:func:`check_min_valid_fraction`).

    Warns
    -----
    UserWarning
        When the input's ``mad`` column holds values: they are not carried to
        the new table (see Notes).

    See Also
    --------
    - ``riseup.preprocessing.wear_from_coverage``: the rule that sets the new
      epochs' ``wear_flag``.
    - ``riseup.preprocessing.build_daily_table``: summarises one participant's
      epochs by calendar day.
    - ``riseup.preprocessing.extract_canonical_tables``: processes one
      participant's raw recordings, and calls this function for its
      ``aggregate_to``.
    - ``riseup.preprocessing.read_canonical_tables``: reads the epoch tables
      that a dataset folder holds.

    Notes
    -----
    ``mad``, the mean amplitude deviation, is the average distance of each
    sample from the mean of its own epoch. An average of the minutes' values
    would describe the variability within minutes under an hour's name, which
    is a different and smaller quantity, so the column is left missing and the
    function warns. The commands that process a device's recordings compute
    ``mad`` and aggregate to hours by default; they say so in a note at the end
    of a build, not in a warning.

    ``n_valid_minutes`` is rounded to a whole minute before the threshold is
    applied. From epochs shorter than a minute, a value within half a minute
    of the threshold can therefore fall on either side of it.

    Aggregate from the shortest epochs you have. A table this function
    wrote can be aggregated again, to a longer epoch, but its averages can
    then differ from those of one aggregation of the shorter epochs, because
    the second aggregation sees the first one's epochs and not their
    minutes. With the default ``weights``, each epoch counts in proportion
    to its ``n_valid_minutes``, the minutes it was worn: a column averaged
    over every minute then leans towards the worn ones, and an epoch with no
    worn minute counts for nothing. And an epoch whose ``wear_flag`` fell
    short of the threshold leaves the columns averaged over worn time
    altogether, though some of its minutes were worn. The sums, and
    ``n_valid_minutes`` from epochs of a minute or longer, come out the same
    either way. Epochs of unknown coverage, with ``n_valid_minutes`` and
    ``wear_flag`` both ``<NA>``, are read as such: they add nothing to the
    longer epochs' ``n_valid_minutes``, and are not a column filled on some
    rows only.

    Only the canonical columns come back. A column the input holds beyond
    them, such as one a study added, is left out without a warning, though
    ``riseup.preprocessing.write_canonical_tables`` writes such a column as
    it is: to keep it at the longer length, summarise it yourself and join
    it to the result on ``participant_id`` and ``timestamp``.

    Examples
    --------
    The examples use a demo dataset of four invented people, each recorded in
    three or four sessions of 41 hours. Make it first, in a terminal:

    ```bash
    python -m riseup.run.demo --data-root riseup-demo-episodic --kind episodic --participants 4
    ```

    One participant's minute epochs, aggregated to hours with the commands'
    settings. The call warns that ``mad`` is not carried over:

    >>> from riseup.preprocessing import aggregate_epochs, read_canonical_tables
    >>> minutes = read_canonical_tables(
    ...     "riseup-demo-episodic",
    ...     tables=["epochs"],
    ...     epoch_length_s=60,
    ...     participant_ids=["sub-demo-001"],
    ... )["epochs"]
    >>> hours = aggregate_epochs(
    ...     minutes,
    ...     target_epoch_length_s=3600,
    ...     worn_only_means=["enmo", "hr_avg", "eda_scl_mean"],
    ...     min_valid_fraction=0.5,
    ... )
    >>> len(minutes), len(hours)
    (7380, 123)

    On the first afternoon the device is off the wrist from 13:02 to 15:52.
    The hour from 13:00 has 2 worn minutes and the hour from 15:00 has 7, so
    neither counts as worn, and their ``enmo`` is the mean over those minutes
    alone. The hour from 14:00 has none, so its ``enmo`` is missing.
    ``temp_avg`` is averaged over every minute that has one, worn or not; but
    the band's sensor reads the skin, and a minute in which it reads the room,
    below 25 °C, has none. So the hour from 14:00 has no ``temp_avg`` either,
    and the hours either side of it average the minutes still above 25 °C:

    >>> shown = ["timestamp", "enmo", "temp_avg", "n_valid_minutes", "wear_flag"]
    >>> hours.loc[16:19, shown].round(3)
                 timestamp   enmo  temp_avg  n_valid_minutes  wear_flag
    16 2025-02-19 12:00:00  0.014    32.942               60       True
    17 2025-02-19 13:00:00  0.013    28.106                2      False
    18 2025-02-19 14:00:00    NaN       NaN                0      False
    19 2025-02-19 15:00:00  0.043    27.300                7      False

    Averaged over every minute instead, the movement of those hours is mostly
    that of a device lying still:

    >>> every_minute = aggregate_epochs(
    ...     minutes, target_epoch_length_s=3600, worn_only_means=[], min_valid_fraction=0.5
    ... )
    >>> every_minute.loc[16:19, ["timestamp", "enmo"]].round(3)
                 timestamp   enmo
    16 2025-02-19 12:00:00  0.014
    17 2025-02-19 13:00:00  0.001
    18 2025-02-19 14:00:00  0.000
    19 2025-02-19 15:00:00  0.005

    The same minutes as 15-minute epochs:

    >>> quarters = aggregate_epochs(
    ...     minutes,
    ...     target_epoch_length_s=900,
    ...     worn_only_means=["enmo", "hr_avg", "eda_scl_mean"],
    ...     min_valid_fraction=0.5,
    ... )
    >>> len(quarters)
    492

    A table can hold minutes whose wear is unknown, such as one brought
    from another tool. An hour whose every minute has unknown wear has
    unknown wear too, not 0 minutes and not worn. Here the minutes of the
    hour from 14:00 are marked unknown:

    >>> import pandas as pd
    >>> marked = minutes.copy()
    >>> in_the_hour = marked["timestamp"].between("2025-02-19 14:00", "2025-02-19 14:59")
    >>> marked.loc[in_the_hour, "wear_flag"] = pd.NA
    >>> marked_hours = aggregate_epochs(
    ...     marked,
    ...     target_epoch_length_s=3600,
    ...     worn_only_means=["enmo", "hr_avg", "eda_scl_mean"],
    ...     min_valid_fraction=0.5,
    ... )
    >>> marked_hours.loc[17:19, ["timestamp", "n_valid_minutes", "wear_flag"]]
                 timestamp  n_valid_minutes  wear_flag
    17 2025-02-19 13:00:00                2      False
    18 2025-02-19 14:00:00             <NA>       <NA>
    19 2025-02-19 15:00:00                7      False

    A call without a wear threshold is refused:

    >>> aggregate_epochs(minutes, target_epoch_length_s=3600, worn_only_means=[])
    Traceback (most recent call last):
        ...
    ValueError: aggregate_epochs needs the coarser wear_flag's threshold: …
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
    # The threshold the coarser wear_flag will be given, checked by the rule wear_from_coverage applies (both
    # given, a fraction outside 0 to 1, minutes outside 0 to the target epoch's), before the aggregation and on
    # an empty table too, rather than once every target epoch has been summed.
    resolve_wear_threshold_minutes(
        epoch_length_s=target_epoch_length_s,
        min_valid_minutes=min_valid_minutes,
        min_valid_fraction=min_valid_fraction,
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
                NotAggregatedWarning,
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
        # A row of unknown coverage counts for nothing, as a row with none does.
        mean_weights = frame["n_valid_minutes"].to_numpy(dtype=float, na_value=0.0)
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

    # One set of weights serves every mean channel: the row's coverage, not each
    # channel's own. That is immaterial for a slowly varying channel. It bites
    # slightly harder for eda_valid_fraction, whose coarser value is weighted by
    # how much accelerometer each part had, not how much EDA; immaterial while
    # the two streams cover the same deployment, which the quality record's
    # epochs_unmatched exists to check. The alternative is a coverage column per
    # channel, which the schema deliberately does not carry.
    #
    # A target epoch whose weights all come out zero (by the worn mask, or
    # where the source's own coverage is zero) gives null, not a value averaged
    # over evidence the source disclaimed.
    for column in _MEAN_CHANNELS:
        out[column] = _weighted_mean(
            frame[column].to_numpy(dtype=float),
            worn_weights if column in worn_only else mean_weights,
            codes,
            n_groups,
        )
    # Summed: a count over a longer epoch is the sum of the counts over its
    # parts. An SCR is attributed to the epoch its peak falls in, so the
    # responses in a coarser bucket are the responses in its parts, counted
    # once each. A bucket with no value stays null and never becomes 0: "this
    # modality did not cover this epoch" is not "nothing happened here", and an
    # unreported hour of steps is unknown, not an hour without walking.
    for column in _SUM_CHANNELS:
        values = frame[column].to_numpy(dtype=float)
        present = ~np.isnan(values)
        totals = np.bincount(codes[present], weights=values[present], minlength=n_groups)
        any_present = np.bincount(codes[present], minlength=n_groups) > 0
        out[column] = np.where(any_present, totals, np.nan)

    # MAD never aggregates -- see the module docstring (schema.NON_AGGREGABLE_SIGNALS).
    for column in schema.NON_AGGREGABLE_SIGNALS:
        out[column] = np.nan

    # Rounding comes before the threshold, so from a source finer than 60 s a
    # coverage within half a minute of the threshold can round across it.
    #
    # Unknown stays unknown: a source epoch of unknown wear (or coverage) adds
    # nothing to the sum, and a target epoch with no known contribution at all
    # gets <NA> minutes, which wear_from_coverage below reads as <NA> wear, never
    # as 0 minutes and not worn. Where at least one contribution is known, the
    # sum and the threshold decide as before.
    known = ~np.isnan(contribution)
    valid_minutes = np.bincount(codes[known], weights=contribution[known], minlength=n_groups)
    any_known = np.bincount(codes[known], minlength=n_groups) > 0
    minutes = pd.array(np.rint(valid_minutes).astype("int64"), dtype="Int64")
    minutes[~any_known] = pd.NA
    out["n_valid_minutes"] = minutes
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
