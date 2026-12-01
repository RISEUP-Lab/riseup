"""Acceptance checks for the dense DL path, against real data.

``segments.py`` and ``dense.py`` materialise nothing, so the only way to know
they are right on a cohort is to hydrate a bounded slice of it and interrogate
the result. This module is those interrogations, and nothing else.

Two checks, and they are not interchangeable
--------------------------------------------
**Every epoch row reaches the array** (:func:`check_mask_matches_sparse_counts`).
The dense array is built by a *merge*, and a merge that fails to match drops
rows silently into ``mask=0`` -- which is indistinguishable from "the device
was not recording". That is not hypothetical: a block spanning
two sessions did exactly this and swallowed a large share of a
participant's data. ``mask.sum()`` against the sparse non-null
count is the assertion that catches it, and it is cheap.

**A slice is a filter** (:func:`check_slices_match_filters`). Everything
downstream of here is a slice, so a slice that disagrees with the timestamp
filter it stands in for is a silently wrong training set. Sampled rather than
exhaustive, because a cohort can enumerate far too many windows to check one by one, and the failure modes
this catches -- an off-by-one in the day origin, a block whose ``first_date``
does not line up with ``row_start`` -- are systematic, not rare.

Why this is a package module and not a notebook cell
----------------------------------------------------
The measurement is a package module and the presentation is not. The arithmetic is then
unit-tested where a notebook cell could not be, and a notebook and a script
that both fold it cannot drift apart.

**Opens no file, allocates nothing of its own.** Frames and arrays in, results
out -- so the caller decides what is affordable to read, which is the property the byte budget rests on. Nothing here is AoU-specific; an Axivity or E4 store is
checked by the same calls.
"""

from __future__ import annotations

import dataclasses

import numpy as np
import pandas as pd

from riseup.preprocessing.windowing import dense

# These checks report counts of *rows* and *windows*; the block summary reports
# quantiles rather than extrema, since an extremum is one participant's value.


@dataclasses.dataclass(frozen=True)
class CheckResult:
    """The outcome of one acceptance check.

    Attributes
    ----------
    name : str
        Short identifier, stable enough to grep a log for.
    passed : bool
        Whether the check held.
    detail : str
        One line, safe to print: aggregates only, never a participant id.
    measurements : dict
        The numbers behind the verdict, for a caller that wants to tabulate
        rather than print. Values are plain ints/floats/strings.
    """

    name: str
    passed: bool
    detail: str
    measurements: dict

    def __str__(self) -> str:  # pragma: no cover - presentation
        return f"[{'PASS' if self.passed else 'FAIL'}] {self.name}: {self.detail}"


def check_mask_matches_sparse_counts(
    epochs: pd.DataFrame,
    mask: np.ndarray,
    *,
    channels: list[str],
) -> CheckResult:
    """Assert every non-null epoch value reached the dense array.

    The precondition is the pipeline's own shape: ``layout`` was planned from
    blocks found in *these* ``epochs``, so every row belongs to some block and
    the expected mask population is simply the sparse non-null count. Call it
    on the same frame that was handed to :func:`dense.hydrate_epochs`.

    Parameters
    ----------
    epochs : pd.DataFrame
        The canonical epoch rows that were hydrated.
    mask : np.ndarray
        The mask :func:`dense.hydrate_epochs` returned, shape
        ``(n_slots, len(channels))``.
    channels : list of str
        The channel axis, in the order it was hydrated in.

    Returns
    -------
    CheckResult
        Passes only when the per-channel totals agree exactly. A shortfall is
        rows that vanished into ``mask=0``; a surplus is a row written twice.
    """
    if mask.shape[1] != len(channels):
        raise ValueError(
            f"mask has {mask.shape[1]} channel columns, but {len(channels)} channels were named"
        )
    absent = [c for c in channels if c not in epochs.columns]
    if absent:
        raise ValueError(f"channels not found in epochs: {absent}")

    per_channel = {}
    worst = 0
    for i, channel in enumerate(channels):
        expected = int(epochs[channel].notna().sum())
        observed = int(mask[:, i].sum())
        per_channel[channel] = {"expected": expected, "observed": observed}
        worst = max(worst, abs(observed - expected))

    passed = worst == 0
    if passed:
        total = sum(v["expected"] for v in per_channel.values())
        detail = f"{total:,} non-null values across {len(channels)} channel(s), all present in the mask"
    else:
        disagreeing = [
            f"{c}: {v['observed']:,} in mask vs {v['expected']:,} in epochs "
            f"({v['observed'] - v['expected']:+,})"
            for c, v in per_channel.items()
            if v["observed"] != v["expected"]
        ]
        detail = "rows did not survive the scatter -- " + "; ".join(disagreeing)

    return CheckResult(
        name="mask_matches_sparse_counts",
        passed=passed,
        detail=detail,
        measurements={"per_channel": per_channel, "max_abs_difference": worst},
    )


def check_slices_match_filters(
    epochs: pd.DataFrame,
    windows: pd.DataFrame,
    layout: pd.DataFrame,
    values: np.ndarray,
    *,
    channels: list[str],
    epoch_length_s: int,
    n_sample: int = 200,
    seed: int = 0,
) -> CheckResult:
    """Assert a dense slice holds exactly the rows a timestamp filter returns.

    Sampled, seeded and therefore reproducible: two runs of one configuration
    check the same windows. Sampling is honest rather than a shortcut -- the
    failures this catches are systematic (a day-origin off-by-one, a block
    whose ``first_date`` and ``row_start`` disagree), so they show on the first
    handful of windows or not at all.

    Parameters
    ----------
    epochs : pd.DataFrame
        The canonical epoch rows that were hydrated.
    windows : pd.DataFrame
        ``segments.enumerate_windows`` output over ``layout``'s blocks.
    layout : pd.DataFrame
        ``dense.plan_dense_layout`` output.
    values : np.ndarray
        The value array :func:`dense.hydrate_epochs` returned.
    channels : list of str
        The channel axis, in hydration order.
    epoch_length_s : int
        Epoch resolution. Required, no default.
    n_sample : int, optional
        How many windows to check. Default 200. Every window is checked when
        there are fewer than this.
    seed : int, optional
        Sampling seed. Default 0.

    Returns
    -------
    CheckResult
        Passes when every sampled window's slice matches its filter, channel by
        channel, and every slice has the length the window's day count implies.
    """
    if not len(windows):
        return CheckResult(
            name="slices_match_filters",
            passed=True,
            detail="no windows to check -- no block was long enough to hold one",
            measurements={"n_windows": 0, "n_checked": 0, "n_mismatched": 0},
        )

    rows = dense.span_rows(windows, layout, epoch_length_s=epoch_length_s)
    resolvable = rows["row_start"].notna().to_numpy()
    candidates = np.flatnonzero(resolvable)
    if not len(candidates):
        return CheckResult(
            name="slices_match_filters",
            passed=False,
            detail=f"none of {len(windows):,} windows resolved to a dense row range",
            measurements={"n_windows": len(windows), "n_checked": 0, "n_mismatched": 0},
        )

    rng = np.random.default_rng(seed)
    n_check = min(n_sample, len(candidates))
    picked = rng.choice(candidates, size=n_check, replace=False)

    # Group the epoch rows once. Filtering the whole frame per window would be
    # O(n_windows * n_epochs) and is what makes a naive version unusable on a
    # real shard.
    by_participant = {pid: frame for pid, frame in epochs.groupby("participant_id", sort=False)}

    per_day = dense.epochs_per_day(epoch_length_s)
    mismatched = 0
    first_failure = ""
    for i in picked:
        window = windows.iloc[int(i)]
        row = rows.iloc[int(i)]
        start, stop = int(row["row_start"]), int(row["row_stop"])
        expected_len = (
            int((window["window_end"] - window["window_start"]).days) * per_day
        )
        if stop - start != expected_len:
            mismatched += 1
            if not first_failure:
                first_failure = (
                    f"slice length {stop - start} where the window spans {expected_len} slots"
                )
            continue

        frame = by_participant.get(window["participant_id"])
        if frame is None:
            mismatched += 1
            if not first_failure:
                first_failure = "a window names a participant absent from the epoch frame"
            continue

        in_span = frame.loc[
            (frame["timestamp"] >= window["window_start"])
            & (frame["timestamp"] < window["window_end"])
        ]
        for c, channel in enumerate(channels):
            sliced = values[start:stop, c]
            sliced = sliced[~np.isnan(sliced)]
            filtered = in_span[channel].dropna().to_numpy(dtype=sliced.dtype)
            if sliced.size != filtered.size or not np.array_equal(
                np.sort(sliced), np.sort(filtered)
            ):
                mismatched += 1
                if not first_failure:
                    first_failure = (
                        f"channel {channel!r}: {sliced.size} values in the slice "
                        f"vs {filtered.size} under the timestamp filter"
                    )
                break

    passed = mismatched == 0
    if passed:
        detail = (
            f"{n_check:,} of {len(windows):,} windows sampled (seed {seed}); "
            f"every slice equals its timestamp filter on all {len(channels)} channel(s)"
        )
    else:
        detail = f"{mismatched:,} of {n_check:,} sampled windows disagree -- first: {first_failure}"

    return CheckResult(
        name="slices_match_filters",
        passed=passed,
        detail=detail,
        measurements={
            "n_windows": int(len(windows)),
            "n_checked": int(n_check),
            "n_mismatched": int(mismatched),
            "n_unresolvable": int((~resolvable).sum()),
            "seed": seed,
        },
    )


def summarise_blocks(blocks: pd.DataFrame) -> pd.DataFrame:
    """Block structure as a one-row-per-statistic frame.

    Quantiles rather than ``min``/``max`` throughout: an extremum is one
    participant's value, and this runs on a governed cohort. Every count is
    exact; a notebook that prints it on a governed cohort
    withholds it at ``schema.DISCLOSURE_FLOOR`` participants or fewer before
    its output is committed.

    Parameters
    ----------
    blocks : pd.DataFrame
        ``segments.find_coverage_blocks`` output.

    Returns
    -------
    pd.DataFrame
        ``statistic`` / ``value`` pairs; empty for no blocks.
    """
    if blocks.empty:
        return pd.DataFrame({"statistic": [], "value": []})

    n_people = blocks["participant_id"].nunique()
    per_person = blocks.groupby("participant_id").size()
    density = blocks["n_recorded_days"].sum() / blocks["n_days"].sum()
    stats = [
        ("participants", f"{n_people:,}"),
        ("blocks", f"{len(blocks):,}"),
        ("blocks per participant (median)", f"{per_person.median():.1f}"),
        ("blocks per participant (p90)", f"{per_person.quantile(0.90):.1f}"),
        ("block length in days (p10)", f"{blocks['n_days'].quantile(0.10):.0f}"),
        ("block length in days (median)", f"{blocks['n_days'].median():.0f}"),
        ("block length in days (p90)", f"{blocks['n_days'].quantile(0.90):.0f}"),
        ("recorded days per block (median)", f"{blocks['n_recorded_days'].median():.0f}"),
        ("density (recorded days / slots)", f"{density:.3f}"),
    ]
    return pd.DataFrame(stats, columns=["statistic", "value"])
