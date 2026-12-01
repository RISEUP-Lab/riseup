"""Canonical daily table: construction, per-day validity, and shared helpers.

``(participant_id, date)``, one row per calendar day. Holds
vendor daily summaries, daily step totals, wear time, resting HR, and -- the
part that already existed but had nowhere canonical to live -- **per-day
validity**.

Why the day-level logic lives here rather than in ``windowing/classical.py``
--------------------------------------------------------------------------
A calendar day is a **calendar unit**, so by the package's tiering criterion
it is canonical: nothing about "was this day valid?" depends on the window
configuration a particular analysis chose. It was previously computed inside
the window sweep purely because the sweep was the only consumer. Now it has one
home, one definition, and a table a consumer can inspect on its own -- adherence
becomes something you can look at, rather than something implied by which
windows survived QC.

``windowing/classical.py`` imports from here, never the reverse.

.. note::
   The windowed sweep does not recompute this validity once per overlapping
   window: ``sweep_windows`` computes it once for the whole recording and slices
   it per window (on a 14-day fixture, a ``length=7, step_size=1`` sweep makes
   8 windows from **1** call). What this module adds is the canonical *table*.

The validity rules
------------------
An **hour** is valid when the worn fraction of its epochs is at least
``min_wear_fraction_per_hour``; ``n_valid_hours`` counts such hours, and the
sweep's hourly matrix keeps only them. A **day** is valid when its **wear
time** -- worn epochs times the epoch length -- reaches
``min_valid_hours_per_day`` hours. That is how the reference implementations
count a day: GGIR's ``g.analyse.perday`` takes
``nvalidhours = length(which(val == 0)) / (3600 / ws3)`` (valid epochs over
epochs per hour) and compares it with ``includedaycrit`` (16 h by default),
and skdh's activity endpoints compare ``N wear hours`` with
``min_wear_time``. Counting clock hours that are each half worn instead
would make a day worn for 30 minutes of every hour -- 12 h of wear -- a valid
day. At 3600 s an hour holds one epoch, so the two counts coincide.

Both thresholds are recorded on every row of the canonical table, beside
``wear_minutes``, which is the same worn-epoch count in minutes: under the
pinned ``"flag"`` rule ``is_valid_day`` is exactly
``wear_minutes >= 60 * min_valid_hours_per_day``, so a validity decision is
auditable standalone and re-deriving it at a different threshold is a filter
rather than a pipeline re-run -- the same discipline the window QC table
follows.

Consecutive-days is deliberately **not** required, mirroring GGIR's own silence
on a consecutive-day criterion. :func:`compute_daily_validity` is public
precisely so a caller wanting that rule can compute run-lengths over
``is_valid_day`` without touching any internals.

Undetermined wear, and why this table reports a lower bound
-----------------------------------------------------------
``epochs.wear_flag`` is nullable: ``<NA>`` means *the source could not tell you*
(``schema.WEAR_FLAG_STATES``). On the accelerometer path that never happens. On
the vendor path it happens a great deal -- some AoU participants carry a
tracker with no heart-rate sensor at all, so every hour they ever recorded is
undetermined under an HR-based rule.

**Two decisions, deliberately different from each other:**

1. ``<NA>`` epochs leave the **denominator** of ``wear_fraction``. The worn
   fraction of an hour is computed over the epochs whose wear was actually
   measured, not over all of them. Charging an undetermined epoch as non-wear
   would be asserting exactly what the ``<NA>`` exists to avoid asserting.
2. ``<NA>`` epochs are never counted as **worn**. ``wear_minutes`` and a
   day's wear time sum only ``True``; ``n_valid_hours`` counts only hours that
   positively met the fraction; an all-``<NA>`` hour yields ``NaN`` and
   ``NaN >= threshold`` is ``False``.

Together those make every wear-derived column a **lower bound** where wear was
undetermined (in that sense only: at 3600 s a worn hour counts 60 minutes of
``wear_minutes`` however much of it the source covered):

    ``is_valid_day = False`` means "not established as valid",
    **not** "established as invalid".

For a participant whose device never reported heart rate, ``is_valid_day`` is
therefore ``False`` on every day, which is *correct under an HR-based
criterion* and says nothing about whether they wore the device. Their step data
is intact and untouched by any of this -- ``steps_total`` is summed over every
epoch in range regardless of ``wear_flag`` -- so a steps-based criterion (All of
Us documents >= 100 steps/day) or a union criterion is derivable downstream from
``steps_total`` and ``n_valid_hours`` with no rebuild. That derivation is
deliberately **not** performed here: it is an analysis choice, and this table
carries the operands rather than a verdict.

Which days get a row
--------------------
Every day from the first complete day to the last (:func:`complete_day_range`),
a day with no epochs included -- it gets an invalid row, since an absent day and
a non-worn one are both "not established as valid" -- **except** a partial day
at any edge of the recording. An edge is where a session starts or stops, not
only where the participant's whole recording does: a deployment ending mid-day
weeks before the next one leaves that day as half-recorded as a final day
(:func:`session_edge_days`). Back-to-back sessions are one recording and leave no
edge between them.

**One edge the first decision buys**, recorded rather than silently guarded:
an hour holding one measured-worn epoch and fifty-nine undetermined ones has a
``wear_fraction`` of 1.0 and counts as a valid hour. It adds one minute to the
day's wear time, so it cannot carry a day to validity; it does reach
``n_valid_hours`` and the sweep's hourly matrix. At AoU's 3600 s resolution
one epoch *is* one hour, so it cannot arise there; a minute-level vendor
source with partial coverage would need a minimum-evidence rule, and adding
one is an undecided scientific question, not a defaulted parameter.
"""

import numpy as np
import pandas as pd

from riseup.preprocessing import schema, timebase
from riseup.preprocessing.schema import DAILY_COLUMNS, DAILY_DTYPES
from riseup.preprocessing.tables.reduce import single_or_none

#: An hour counts as valid when at least this fraction of its epochs are worn.
DEFAULT_MIN_WEAR_FRACTION_PER_HOUR: float = 0.5

#: A day counts as valid when it holds at least this many hours of wear time
#: (worn epochs times the epoch length): GGIR's ``includedaycrit`` default.
DEFAULT_MIN_VALID_HOURS_PER_DAY: int = 16

SECONDS_PER_HOUR: int = 3600

#: The named rules for deriving an hour's wear from an epoch frame.
#:
#: Named rather than a boolean flag, and **undefaulted at every call site**, for
#: the reason a pathway's own wear rule is: choosing between them is
#: a scientific decision about a whole cohort, and a default is how such a choice
#: reaches a store without anyone having made it.
#:
#: ``"flag"``
#:     ``wear_flag`` exactly as the source gave it. The behaviour this module has
#:     always had, and the rule the **canonical** ``daily`` table is pinned to.
#:
#: ``"flag_or_signal"``
#:     ``wear_flag | (signal > 0)`` -- a positive signal reading is evidence the
#:     device was on a moving wrist, so it rescues an hour the primary sensor
#:     could not determine. Evaluated on nullable booleans, so ``<NA> | True`` is
#:     ``True`` while ``<NA> | False`` stays ``<NA>``: it can only ever *add*
#:     evidence, never assert non-wear. On a vendor source with undetermined
#:     hours it can raise the share of determined hours by several points.
#:
#: 🛑 **The guard on ``"flag_or_signal"``, and why it is not an optimisation.**
#: The rule applies only to a subject with **at least one determined**
#: ``wear_flag``. A subject with none -- an AoU participant whose
#: tracker has no heart-rate sensor -- falls back to ``"flag"`` unchanged.
#:
#: The reason is that a signal-based rule **cannot call a sleeping hour worn**.
#: For someone whose device reports HR most of the time, a stepping hour HR
#: missed is additional evidence about an hour already partly observed. For
#: someone whose device reports none, steps are the *only* evidence, so the rule
#: reconstructs their waking day and discards their night -- and ``signal_mean``
#: silently becomes a mean *conditional on activity*. Measured on a synthetic
#: record whose waking day was shortened from 16 h to 11 h: the true 24 h mean
#: fell 253 -> 173 while the reported mean did not move from ~380. For a
#: mood-episode model that is worse than excluding the participant, because
#: reduced activity is the signal being looked for and this erases exactly it.
#: Such participants are served instead by ``windowing/classical.py``'s
#: ``"observed"`` descriptive gate, which keeps a 24-hour denominator.
#:
#: 🛑 **``"flag_or_signal"`` is only meaningful for a COUNT-LIKE signal, and it
#: overrides a measured ``False``.** ``> 0`` is read as "the wrist moved", which
#: is true of ``steps`` and false of a continuous channel: ``enmo`` is non-zero
#: on a desk, so every epoch would test positive and an hour the source
#: positively reported as non-wear would be flipped to worn. That override is
#: deliberate for steps -- a step is evidence that outranks a failed
#: HR-coverage check -- and it is wrong for a
#: raw-accelerometer channel. This module is cross-cohort and cannot know which
#: it was handed, so the rule is **not** inferred from the column name here: the
#: caller chooses, which is why the parameter is required. The Axivity and E4 pathways pass
#: ``"flag"``. The sweep is that caller, and it **refuses** the
#: rule on any column outside ``windowing/classical.COUNT_LIKE_SIGNALS`` -- so
#: the override below is reachable only through this function directly.
HOURLY_WEAR_RULES: tuple[str, ...] = ("flag", "flag_or_signal")

#: The reduced, non-canonical shape :func:`compute_daily_validity` returns --
#: validity alone, without the provenance columns the canonical table carries.
DAILY_VALIDITY_COLUMNS: list[str] = ["date", "n_valid_hours", "is_valid_day"]
DAILY_VALIDITY_DTYPES: dict[str, str] = {
    "date": "datetime64[ns]",
    "n_valid_hours": "int64",
    "is_valid_day": "bool",
}

HOURS_PER_DAY: int = 24


def validate_single_subject(epochs: pd.DataFrame) -> None:
    """Assert an epoch table holds exactly one subject, resolution and source.

    Raises
    ------
    ValueError
        Naming the offending column and the values found.
    """
    for column in ("participant_id", "epoch_length_s", "source"):
        if epochs[column].nunique() > 1:
            raise ValueError(
                f"epochs must contain a single {column}, got {sorted(epochs[column].unique())}"
            )


def complete_day_range(
    epochs: pd.DataFrame, epoch_length_s: int
) -> tuple[pd.Timestamp, pd.Timestamp, pd.DatetimeIndex]:
    """First/last complete-day midnight boundaries and the dates between them.

    A partial leading or trailing day is excluded from the range entirely --
    not zero-padded, not included as a short day. A half-recorded day is not a
    day with less data; it is a day whose denominator is wrong, and averaging
    over it silently reports a lower activity level rather than a missing one.

    This is the **outer** range only. A recording of several deployments also
    starts and stops mid-day between them; the ``daily`` table drops those days
    too, through :func:`recorded_complete_days`. The classical sweep uses this
    range for its hourly matrix and clips each coverage block on its own.

    Returns
    -------
    tuple
        ``(first_midnight, last_midnight, dates)``. ``dates`` is empty when the
        recording does not span a single complete calendar day.
    """
    first_ts = epochs["timestamp"].min()
    last_end = epochs["timestamp"].max() + pd.Timedelta(epoch_length_s, "s")

    first_midnight = first_ts.normalize()
    if first_ts != first_midnight:
        first_midnight += pd.Timedelta(1, "D")

    last_midnight = last_end.normalize()

    if last_midnight <= first_midnight:
        return first_midnight, last_midnight, pd.DatetimeIndex([])

    dates = pd.date_range(first_midnight, last_midnight, freq="D", inclusive="left")
    return first_midnight, last_midnight, dates


def session_edge_days(epochs: pd.DataFrame, epoch_length_s: int) -> pd.DatetimeIndex:
    """Partial days at every edge of the recording -- each session's, not only the ends.

    :func:`complete_day_range` drops a partial first and last day of the
    participant's **whole** recording. The same reasoning holds at every place
    the recording starts or stops: a deployment ending at 10:30 on 15 July,
    with the next one weeks later, leaves 15 July as half-recorded as a final
    day would be, and it would otherwise become a row whose totals are
    understated and whose ``is_valid_day`` can still read ``True`` (a session
    starting at 07:00 leaves 17 hours, over the 16-hour threshold).

    Sessions that abut are one recording (``timebase.session_spans``), so a day
    two back-to-back deployments fully cover is not an edge. A session-less or
    single-session table has one span, whose edges are exactly the days
    :func:`complete_day_range` already drops -- so this changes nothing there.

    Parameters
    ----------
    epochs : pd.DataFrame
        One participant's epoch table.
    epoch_length_s : int
        The table's epoch length.

    Returns
    -------
    pd.DatetimeIndex
        The midnight of each partial edge day, sorted and unique.
    """
    spans = timebase.session_spans(epochs, epoch_length_s)[["span_first", "span_last"]]
    edges: set[pd.Timestamp] = set()
    for first, last in spans.drop_duplicates().itertuples(index=False):
        end = last + pd.Timedelta(epoch_length_s, "s")
        if first != first.normalize():
            edges.add(first.normalize())
        if end != end.normalize():
            edges.add(end.normalize())
    return pd.DatetimeIndex(sorted(edges), dtype="datetime64[ns]")


def recorded_complete_days(epochs: pd.DataFrame, epoch_length_s: int) -> pd.DatetimeIndex:
    """The days the ``daily`` table has a row for.

    Every day in :func:`complete_day_range`, **including** a day with no epochs
    at all (a gap between deployments, padded as an invalid row), minus the
    partial days at any edge of the recording (:func:`session_edge_days`). The
    one definition :func:`build_daily_table` and :func:`compute_daily_validity`
    share, so the table and the reduced validity frame cannot disagree about
    which days exist.
    """
    _, _, dates = complete_day_range(epochs, epoch_length_s)
    if len(dates) == 0:
        return dates
    return dates.difference(session_edge_days(epochs, epoch_length_s))


def effective_wear(
    wear: np.ndarray,
    signal: np.ndarray,
    wear_rule: str,
    *,
    determined: bool | np.ndarray,
) -> np.ndarray:
    """Per-epoch wear under ``wear_rule``: the one place :data:`HOURLY_WEAR_RULES` is interpreted.

    On arrays, so a whole-record caller (:func:`_effective_wear`, this module's
    hourly summary) and a causal one (the online stream,
    ``windowing/features/day.py``, which may read only a person's data up to
    the window it computes) apply one rule. ``wear`` is ``wear_flag`` as
    float: 1.0 worn, 0.0 not worn, NaN undetermined; the result has the same
    coding. Under ``"flag_or_signal"`` an epoch with a positive ``signal`` is
    worn (``wear_flag | (signal > 0)`` on nullable booleans: ``<NA> | True`` is
    True, ``<NA> | False`` stays ``<NA>``; a missing signal is no evidence),
    **where** ``determined`` holds: the guard, which falls back to ``"flag"``
    for a subject whose device has reported no determined ``wear_flag``.

    Parameters
    ----------
    wear, signal : numpy.ndarray
        Of one shape, float64.
    wear_rule : str
        A member of :data:`HOURLY_WEAR_RULES`.
    determined : bool or numpy.ndarray
        Whether the subject has reported a determined ``wear_flag``: over the
        whole record for a whole-record caller, up to the epoch's own window
        for a causal one; broadcast against ``wear``.

    Raises
    ------
    ValueError
        An unknown rule.
    """
    if wear_rule not in HOURLY_WEAR_RULES:
        raise ValueError(f"wear_rule must be one of {list(HOURLY_WEAR_RULES)}, got {wear_rule!r}")
    wear = np.asarray(wear, dtype="float64")
    if wear_rule == "flag":
        return wear.copy()
    # THE GUARD. See HOURLY_WEAR_RULES for the measurement behind
    # it. A device that never reported wear cannot have an hour "rescued" --
    # it can only have its waking half reconstructed and its night discarded,
    # which changes what signal_mean means instead of measuring more of it.
    stepped = np.nan_to_num(np.asarray(signal, dtype="float64"), nan=0.0) > 0
    return np.where(stepped & np.asarray(determined, dtype=bool), 1.0, wear)


def _effective_wear(
    epochs: pd.DataFrame,
    in_range: pd.DataFrame,
    signal_column: str,
    wear_rule: str,
) -> pd.Series:
    """This subject's per-epoch wear under ``wear_rule``, as a nullable boolean (:func:`effective_wear`).

    Both the ``wear_fraction`` denominator and the ``signal_mean`` numerator
    take the result, so the two cannot disagree about which epochs were worn.

    Parameters
    ----------
    epochs : pd.DataFrame
        The subject's **whole** frame. Only the guard reads it, and it reads the
        whole frame on purpose: whether a device can report wear at all is a
        property of the participant, not of the date range being summarised, so
        the rule must not flip between one call and the next.
    in_range : pd.DataFrame
        The rows inside ``dates``, which is what the returned series indexes.
    signal_column, wear_rule
        As :func:`hourly_summary`.
    """
    wear = in_range["wear_flag"].astype("boolean")
    if wear_rule == "flag":
        return wear
    coded = np.where(wear.isna().to_numpy(), np.nan, wear.fillna(False).to_numpy(dtype=bool).astype("float64"))
    signal = pd.to_numeric(in_range[signal_column], errors="coerce").to_numpy(dtype="float64", na_value=np.nan)
    out = effective_wear(coded, signal, wear_rule, determined=bool(epochs["wear_flag"].notna().any()))
    return pd.Series(pd.array(np.where(np.isnan(out), None, out == 1.0), dtype="boolean"), index=in_range.index)


def hourly_summary(
    epochs: pd.DataFrame,
    dates: pd.DatetimeIndex,
    signal_column: str,
    min_wear_fraction_per_hour: float,
    *,
    wear_rule: str,
) -> pd.DataFrame:
    """One row per ``(date, hour)`` for every hour of every date in ``dates``.

    Includes hours with **zero** epochs -- a real recording gap -- as
    ``n_epochs=0``, ``n_worn_epochs=0``, ``wear_fraction=0``,
    ``signal_mean=NaN``, ``is_valid_hour=False``, rather than omitting the
    row. An absent hour and a zero-activity hour are different facts, and a
    table that cannot tell them apart pushes that ambiguity onto every
    downstream consumer.

    ``n_worn_epochs`` counts the hour's epochs worn under ``wear_rule``
    (``<NA>`` never counts); :func:`daily_validity` sums it into a day's wear
    time.

    Parameters
    ----------
    epochs : pd.DataFrame
        One subject's canonical epoch table.
    dates : pd.DatetimeIndex
        The calendar days to summarise, one row per hour of each.
    signal_column : str
        The epoch column averaged into ``signal_mean``. Under
        ``wear_rule="flag_or_signal"`` it is also read as wear evidence.
    min_wear_fraction_per_hour : float
        An hour is valid when this fraction of its *measured* epochs were worn.
    wear_rule : str
        A member of :data:`HOURLY_WEAR_RULES`. **Required and keyword-only,
        with no default** -- it decides which hours count as observed, which
        decides ``is_valid_day``, which decides which windows pass QC. That is
        a scientific choice, and such a choice is never inherited from a
        default.

        The **canonical** ``daily`` table is pinned to ``"flag"`` --
        :func:`build_daily_table` and :func:`compute_daily_validity` pass it
        inline and do not expose this parameter. See those functions for why.

    Raises
    ------
    ValueError
        If ``wear_rule`` names no known rule.
    """
    if wear_rule not in HOURLY_WEAR_RULES:
        raise ValueError(
            f"unknown wear_rule {wear_rule!r}; expected one of "
            f"{list(HOURLY_WEAR_RULES)}. There is deliberately no default: see "
            "tables/daily.HOURLY_WEAR_RULES."
        )
    columns = [
        "date",
        "hour",
        "n_epochs",
        "n_worn_epochs",
        "wear_fraction",
        "signal_mean",
        "is_valid_hour",
        "masked_signal_mean",
    ]
    if len(dates) == 0:
        return pd.DataFrame(columns=columns)

    range_start, range_end = dates[0], dates[-1] + pd.Timedelta(1, "D")
    in_range = epochs[
        (epochs["timestamp"] >= range_start) & (epochs["timestamp"] < range_end)
    ].copy()
    in_range["date"] = in_range["timestamp"].dt.floor("D")
    in_range["hour"] = in_range["timestamp"].dt.hour
    # Derived once and used by BOTH the denominator and the numerator below.
    in_range["_wear_effective"] = _effective_wear(
        epochs, in_range, signal_column, wear_rule
    )

    full_index = pd.MultiIndex.from_product(
        [dates, range(HOURS_PER_DAY)], names=["date", "hour"]
    )

    grouped = in_range.groupby(["date", "hour"])
    n_epochs = grouped.size().reindex(full_index, fill_value=0)
    # THE DENOMINATOR DECISION. `.mean()` on a nullable boolean
    # skips <NA>, so an epoch whose wear could not be determined leaves BOTH the
    # numerator and the denominator -- the fraction is over what was actually
    # measured. See this module's "Undetermined wear" note for why, and for the
    # one edge that buys.
    #
    # Three distinguishable outcomes, and they must stay distinguishable:
    #   0.0  -- the hour has no epochs at all (a recording gap; fill_value)
    #   0.0  -- the hour has epochs and none were worn (measured)
    #   NaN  -- the hour has epochs and NONE could be determined
    # The first two are conflated here; `n_epochs` separates them. For the
    # third, `NaN >= threshold` is
    # False, so such an hour is not valid -- which is the lower bound.
    wear_fraction = grouped["_wear_effective"].mean().reindex(full_index, fill_value=0.0)

    # `.fillna(False)` rather than relying on boolean indexing to drop <NA>:
    # pandas has changed whether that raises or silently treats NA as False
    # between versions, and the conservative reading is the one we want stated.
    worn_mask = in_range["_wear_effective"].fillna(False).astype(bool)
    worn = in_range[worn_mask]
    signal_mean = worn.groupby(["date", "hour"])[signal_column].mean().reindex(full_index)
    n_worn_epochs = worn.groupby(["date", "hour"]).size().reindex(full_index, fill_value=0)

    hourly = pd.DataFrame(index=full_index)
    hourly["n_epochs"] = n_epochs.astype(int)
    hourly["n_worn_epochs"] = n_worn_epochs.astype(int)
    # Float64 -> float64: <NA> becomes NaN, which the `>=` below reads as False.
    hourly["wear_fraction"] = wear_fraction.astype(float)
    hourly["signal_mean"] = signal_mean.astype(float)
    hourly["is_valid_hour"] = hourly["wear_fraction"] >= min_wear_fraction_per_hour
    hourly["masked_signal_mean"] = np.where(
        hourly["is_valid_hour"], hourly["signal_mean"], np.nan
    )

    return hourly.reset_index()[columns]


def daily_validity(
    hourly: pd.DataFrame, min_valid_hours_per_day: int, *, epoch_length_s: int
) -> pd.DataFrame:
    """Collapse an :func:`hourly_summary` into per-day validity: the one definition of a valid day.

    A day is valid when its **wear time** reaches ``min_valid_hours_per_day``
    hours, wear time being the day's worn epochs (``n_worn_epochs`` summed over
    its hours) times ``epoch_length_s``. This is GGIR's formulation
    (``g.analyse.perday``: ``nvalidhours = length(which(val == 0)) /
    (3600 / ws3)``, compared with ``includedaycrit``) and skdh's (``N wear
    hours`` against ``min_wear_time``). The comparison is made in whole
    seconds, so a day at exactly the threshold is valid.

    ``n_valid_hours`` keeps its own meaning, the clock hours that are each
    valid under ``min_wear_fraction_per_hour``; it is reported beside the
    verdict, not used for it. At 3600 s an hour is one epoch, so a valid hour
    is a worn hour and the two rules give the same days.

    The canonical ``daily`` table (:func:`build_daily_table`,
    :func:`compute_daily_validity`) and the classical sweep
    (``windowing/classical.sweep_windows``) all call this, so the table and
    the sweep cannot disagree about which days are valid.

    Parameters
    ----------
    hourly : pd.DataFrame
        :func:`hourly_summary`'s output.
    min_valid_hours_per_day : int
        Hours of wear time a valid day needs.
    epoch_length_s : int
        The epochs' resolution, in seconds. Required: it is what turns a count
        of worn epochs into time.

    Returns
    -------
    pd.DataFrame
        ``date``, ``n_valid_hours``, ``is_valid_day``, one row per date of
        ``hourly``.
    """
    if hourly.empty:
        return pd.DataFrame(columns=DAILY_VALIDITY_COLUMNS)
    if int(epoch_length_s) <= 0:
        raise ValueError(f"epoch_length_s must be a positive number of seconds, got {epoch_length_s!r}")

    by_date = hourly.groupby("date")
    daily = by_date["is_valid_hour"].sum().reset_index(name="n_valid_hours")
    daily["n_valid_hours"] = daily["n_valid_hours"].astype(int)
    wear_s = by_date["n_worn_epochs"].sum().to_numpy(dtype="int64") * int(epoch_length_s)
    daily["is_valid_day"] = wear_s >= min_valid_hours_per_day * SECONDS_PER_HOUR
    return daily


def compute_daily_validity(
    epochs: pd.DataFrame,
    *,
    signal_column: str,
    min_wear_fraction_per_hour: float = DEFAULT_MIN_WEAR_FRACTION_PER_HOUR,
    min_valid_hours_per_day: int = DEFAULT_MIN_VALID_HOURS_PER_DAY,
) -> pd.DataFrame:
    """Per-calendar-day validity for a single subject's epoch table.

    The reduced ``date``/``n_valid_hours``/``is_valid_day`` shape, without the
    provenance columns of the canonical table -- see :func:`build_daily_table`
    for that. Public so a caller wanting a stricter rule (N *consecutive* valid
    days, say, which this package does not enforce by default) can compute
    run-lengths over ``is_valid_day`` directly.

    Parameters
    ----------
    epochs : pd.DataFrame
        A single subject's canonical epoch-level table.
    signal_column : str
        Epoch column fed to ``hourly_summary``, e.g. ``"enmo"``. **Validated
        against ``epochs``, but inert** -- see below.
        🛑 **It cannot change this function's output**. Under the ``wear_rule="flag"`` this function pins
        inline, ``_effective_wear`` returns ``wear_flag`` and never reads the
        column; the only surviving consumer is ``hourly_summary``'s
        ``signal_mean``/``masked_signal_mean``, which neither ``daily_validity``
        nor :data:`~riseup.preprocessing.schema.DAILY_COLUMNS` carries. It stays
        **required** so that a caller states which column it means, and so the
        day a signal-reading wear rule is adopted here the parameter is already
        in place -- a test pins the current inertness, and would fail loudly on
        that day.
    min_wear_fraction_per_hour : float
        The worn share that makes an hour valid (``n_valid_hours``).
    min_valid_hours_per_day : int
        The hours of wear time that make a day valid (:func:`daily_validity`).

    Returns
    -------
    pd.DataFrame
        One row per day of :func:`recorded_complete_days`: the complete-day
        range, including days with no epochs at all, minus a partial day at any
        edge of the recording. Empty (0 rows, correctly typed) if ``epochs`` is empty
        or spans fewer than one complete calendar day.
    """
    empty = pd.DataFrame(columns=DAILY_VALIDITY_COLUMNS).astype(DAILY_VALIDITY_DTYPES)

    if epochs.empty:
        return empty

    if signal_column not in epochs.columns:
        raise ValueError(f"signal_column {signal_column!r} not found in epochs columns")
    validate_single_subject(epochs)

    epoch_length_s = int(epochs["epoch_length_s"].iloc[0])
    epochs_sorted = epochs.sort_values("timestamp")

    dates = recorded_complete_days(epochs_sorted, epoch_length_s)
    if len(dates) == 0:
        return empty

    # PINNED, not defaulted. The canonical `daily` table's
    # `is_valid_day` stays HR-based and stays a lower bound: both operands ride
    # on the epoch row, so a steps-based or union criterion is derivable
    # downstream as a FILTER, while changing it here would mean a cohort-scale
    # rebuild for a value nobody has to store. Pinning rather than exposing the
    # parameter means the choice is visible in one place and a caller cannot
    # move it.
    hourly = hourly_summary(
        epochs_sorted, dates, signal_column, min_wear_fraction_per_hour,
        wear_rule="flag",
    )
    daily = daily_validity(hourly, min_valid_hours_per_day, epoch_length_s=epoch_length_s)
    return daily[DAILY_VALIDITY_COLUMNS].astype(DAILY_VALIDITY_DTYPES)


def build_daily_table(
    epochs: pd.DataFrame,
    *,
    signal_column: str,
    min_wear_fraction_per_hour: float = DEFAULT_MIN_WEAR_FRACTION_PER_HOUR,
    min_valid_hours_per_day: int = DEFAULT_MIN_VALID_HOURS_PER_DAY,
) -> pd.DataFrame:
    """Build the canonical ``daily`` table from one subject's epoch table.

    Everything derivable from epochs is derived; everything that is not is left
    null rather than invented. Concretely, ``resting_hr`` has no epoch-level
    source on any path and is always null here -- a vendor daily summary
    supplies it, and a vendor adapter is where that belongs.

    Parameters
    ----------
    epochs : pd.DataFrame
        A single subject's canonical epoch-level table.
    signal_column : str
        Epoch column fed to ``hourly_summary``, e.g. ``"enmo"`` for the
        accelerometer path. **Validated against ``epochs``, but inert** -- see
        below.
        🛑 **It cannot change this function's output**. Under the ``wear_rule="flag"`` this function pins
        inline, ``_effective_wear`` returns ``wear_flag`` and never reads the
        column; the only surviving consumer is ``hourly_summary``'s
        ``signal_mean``/``masked_signal_mean``, which neither ``daily_validity``
        nor :data:`~riseup.preprocessing.schema.DAILY_COLUMNS` carries. It stays
        **required** so that a caller states which column it means, and so the
        day a signal-reading wear rule is adopted here the parameter is already
        in place -- a test pins the current inertness, and would fail loudly on
        that day.
    min_wear_fraction_per_hour : float
        The worn share that makes an hour valid (``n_valid_hours``). Recorded
        on every output row.
    min_valid_hours_per_day : int
        The hours of wear time that make a day valid (:func:`daily_validity`).
        Recorded on every output row.

    Returns
    -------
    pd.DataFrame
        The canonical ``daily`` table -- passes
        ``schema.assert_canonical_daily``. Empty (0 rows, correctly typed) if
        ``epochs`` is empty or spans fewer than one complete calendar day.

    Notes
    -----
    ``wear_minutes`` is the day's worn epochs times the epoch length, in
    minutes: the wear time :func:`daily_validity` compares with
    ``min_valid_hours_per_day``, so under the pinned ``"flag"`` rule
    ``is_valid_day`` is exactly ``wear_minutes >= 60 * min_valid_hours_per_day``.
    At 60 s it is the minutes the source showed worn. At a coarser resolution
    the epoch is the unit of measurement: at 3600 s a day with 20 worn epochs
    reports 1200 minutes, each worn hour counting 60 minutes however much of it
    the source covered (that coverage is the ``epochs`` row's
    ``n_valid_minutes``).

    **Every wear-derived column here is a LOWER BOUND** where the source could
    not determine wear -- see this module's "Undetermined wear" section.
    ``wear_minutes``, ``n_valid_hours`` and ``is_valid_day`` all count only what
    was *proven*, so ``is_valid_day = False`` reads as "not established as
    valid", not "established as invalid". ``steps_total`` is unaffected: it is
    summed over every epoch in range regardless of ``wear_flag``, which is what
    lets a steps-based validity criterion be derived downstream.
    """
    empty = pd.DataFrame(columns=DAILY_COLUMNS).astype(DAILY_DTYPES)

    if epochs.empty:
        return empty
    if signal_column not in epochs.columns:
        raise ValueError(f"signal_column {signal_column!r} not found in epochs columns")
    validate_single_subject(epochs)

    epoch_length_s = int(epochs["epoch_length_s"].iloc[0])
    epochs_sorted = epochs.sort_values("timestamp")
    dates = recorded_complete_days(epochs_sorted, epoch_length_s)
    if len(dates) == 0:
        return empty

    # PINNED, not defaulted. The canonical `daily` table's
    # `is_valid_day` stays HR-based and stays a lower bound: both operands ride
    # on the epoch row, so a steps-based or union criterion is derivable
    # downstream as a FILTER, while changing it here would mean a cohort-scale
    # rebuild for a value nobody has to store. Pinning rather than exposing the
    # parameter means the choice is visible in one place and a caller cannot
    # move it.
    hourly = hourly_summary(
        epochs_sorted, dates, signal_column, min_wear_fraction_per_hour,
        wear_rule="flag",
    )
    validity = daily_validity(
        hourly, min_valid_hours_per_day, epoch_length_s=epoch_length_s
    ).set_index("date")

    in_range = epochs_sorted[
        (epochs_sorted["timestamp"] >= dates[0])
        & (epochs_sorted["timestamp"] < dates[-1] + pd.Timedelta(1, "D"))
    ].copy()
    in_range["date"] = in_range["timestamp"].dt.floor("D")
    by_date = in_range.groupby("date")

    minutes_per_epoch = epoch_length_s / 60.0
    # `.sum()` skips <NA>, so this counts only epochs PROVEN worn -- a lower
    # bound, never an estimate. An undetermined epoch adds nothing rather than
    # being charged as non-wear.
    wear_minutes = (
        by_date["wear_flag"].sum().reindex(dates, fill_value=0) * minutes_per_epoch
    )
    # Vendor-only channel: a day with no reported steps is unknown, not zero,
    # so an absent column stays NaN rather than summing to 0.
    steps_total = (
        by_date["steps"].sum(min_count=1).reindex(dates)
        if "steps" in epochs.columns
        else pd.Series(np.nan, index=dates)
    )

    # A calendar day CAN straddle two deployments, so `single_or_none` reduces
    # to <NA> rather than picking whichever came first; see tables/reduce.py.
    # Days with no epochs in range get <NA> too, via the reindex.
    #
    # How often a day carries two sessions depends on how densely a cohort
    # deploys: where participants return the device and are re-deployed days
    # later, no day does. The reduction is right either way.
    session_by_date = (
        by_date[schema.SESSION_COLUMN].agg(single_or_none).reindex(dates)
        if schema.SESSION_COLUMN in epochs.columns
        else pd.Series(pd.NA, index=dates, dtype="string")
    )

    daily = pd.DataFrame(
        {
            "participant_id": epochs_sorted["participant_id"].iloc[0],
            "session_id": pd.array(session_by_date.to_numpy(), dtype="string"),
            "date": dates,
            "steps_total": steps_total.to_numpy(dtype=float),
            "wear_minutes": wear_minutes.to_numpy(dtype=float),
            # No epoch-level source on any path -- a vendor daily summary
            # supplies this, not an epoch table.
            "resting_hr": np.nan,
            "n_valid_hours": validity["n_valid_hours"].reindex(dates, fill_value=0).to_numpy(),
            "is_valid_day": validity["is_valid_day"].reindex(dates, fill_value=False).to_numpy(),
            "min_wear_fraction_per_hour": float(min_wear_fraction_per_hour),
            "min_valid_hours_per_day": int(min_valid_hours_per_day),
            "source": epochs_sorted["source"].iloc[0],
        }
    )
    return daily[DAILY_COLUMNS].astype(DAILY_DTYPES)
