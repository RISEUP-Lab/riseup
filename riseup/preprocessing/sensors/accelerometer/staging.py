"""Epoch-level sleep/wake labels. Raw accelerometer signal only.

Joins ``sleep_window.py``'s per-night outputs onto the epoch grid
``epoching.py`` built, producing the canonical ``sleep_stage`` column
(``schema.py``). Consumed by ``sensors/accelerometer/sleep_episodes.py``
to build the ``sleep_episodes`` table (person/night grain) for the
research-grade path, in parallel with the commercial path's
vendor-passthrough-plus-QC route through a vendor adapter.

Design:

- ``sleep_stage`` is a three-level nullable category: ``"asleep"``,
  ``"awake_in_spt"`` (awake but within a night's detected TSO window --
  distinguishes sleep-onset latency/WASO from daytime wake), ``"wake"``
  (everywhere else, including an assumed whole night when HDCZA found no
  TSO at all). ``wear_flag=False`` overrides all of the above to ``null``,
  applied last -- a non-worn or gap-filled sample shouldn't produce a
  trusted sleep/wake label regardless of what Cole-Kripke computed on it.
- There is no ``tso_detected`` epoch column: it would be a per-night fact
  denormalised onto every epoch of its day. A consumer wanting to tell a real Cole-Kripke-derived
  ``"wake"`` apart from one merely assumed because HDCZA found no TSO that
  night reads it off the interval table, where a detected night has a
  row and an undetected one has none. This module still computes the day
  match itself -- see below -- because ``sleep_stage`` depends on it.

**Day-boundary source**: rather than re-deriving day windows from
``GetDayWindowIndices``'s raw sample-index output (which ``sleep_window.py``
doesn't expose), this module reuses ``nightly``'s own
``day_start_timestamp``/``day_end_timestamp`` columns -- present in
``skdh.sleep.sleep.Sleep``'s results dict (confirmed by reading its
installed source) and already carried through by
``sleep_window._build_nightly``'s generic snake_case pass-through, even
though no earlier step in this pipeline reads them. ``GetDayWindowIndices``
generates day windows covering ``[time[0], time[-1]]`` of the raw signal it
was run on, and ``sleep_window.meet_day_windows`` makes each window end at the
sample the next one starts at, so the windows tile the signal: a window holds
the epochs from its ``day_start_timestamp`` up to, not including, its
``day_end_timestamp``, the next window's start, and every epoch built from
that same signal falls inside exactly one nightly day window. :func:`stage_sleep`
treats an epoch that doesn't as a real bug (mismatched inputs) and raises,
rather than silently degrading the match to a guess. That raise, and the
boundary handling below, outlived ``tso_detected``: ``day_n`` comes from the
same match and is half the join key for the minute-level Cole-Kripke lookup
that assigns ``sleep_stage``, so an unmatched epoch would fail there instead
-- later, and less legibly.

**One real edge case, handled rather than raised on**: the first/last
``day_start_timestamp``/``day_end_timestamp`` in ``nightly`` are snapped by
skdh to the *actual* first/last raw-signal sample seen
(``GetDayWindowIndices``'s window search is index-based, not clock-based --
confirmed by reading its installed source), not to the theoretical
clock-aligned boundary it targets. Since ``epoching.py``'s epoch bins are
clock-aligned (e.g. a 60s bin floors to the minute), the recording's very
first/last epoch can floor to up to one epoch-width before/after that
snapped timestamp, even though it structurally belongs to the first/last
day -- nothing precedes or follows the recording itself.
:func:`stage_sleep` extends just those two boundary timestamps to
+-infinity before matching, rather than raising on this specific,
well-understood artifact; any *other* gap between two nightly windows still
raises, since day windows tile contiguously everywhere else.

**Which minute labels an epoch.** skdh scores minute *i* of a day
window from the samples ``[start + i min, start + (i + 1) min)``, where
``start`` is the window's first sample, and ``sleep_window`` stamps the
minute with that start. The stamp is **rounded to the nearest minute**, and
an epoch takes the label of the minute whose rounded stamp is the epoch's own
minute: a stamp of 00:26:59.989 labels the minute from 00:27, whose data it
covers but for 11 ms. That is exact for every day window that starts at the
base hour: skdh starts it at the sample nearest noon
(``skdh.preprocessing.window_days``), ``Sleep._get_date`` returns that
sample's time unchanged, so every stamp lies within half a sample of a whole
minute. A session's **first** day window starts at its first sample instead
(measured, skdh 0.17.15), at any second of a minute; there the rounded minute
is the one holding most of the epoch's data, and a 60 s epoch is labelled
from the skdh minute that covers more than half of it. A stamp exactly on the
half minute (a first window whose first sample fell on :30.000) covers two
clock minutes equally and is rounded **up**, so consecutive stamps never
share a minute.

**Which epochs are in the sleep window** is decided on the clock, by
:func:`in_sleep_window`: an epoch whose **span overlaps** the window from
``sleep_onset`` to ``wake_time`` (``nightly``'s ``tso_start``/``tso_end``), the
same rule ``sleep_episodes.aggregate_sleep_episodes`` counts a night's epochs
by. So the epoch holding ``sleep_onset`` is in the window, as the minute
holding it is in skdh's own slice ``predictions[tso_start:tso_stop]``; the
epoch holding ``wake_time`` is too, labelled from ``predictions[tso_stop]``,
the minute skdh's floored window end leaves out of its endpoints, which
``sleep_window`` carries because Cole-Kripke ran over the whole day window;
and the epoch before ``floor(sleep_onset)``, whose span ends at or before
onset, never is. Nor is an epoch that starts exactly at ``wake_time``: the night
ends at waking. ``sleep_window`` gives both times in whole nanoseconds, so that
no rounding error decides either edge.
"""

import numpy as np
import pandas as pd

from riseup.preprocessing.schema import EPOCH_COLUMNS, EPOCH_DTYPES

SLEEP_STAGES: tuple[str, ...] = ("asleep", "awake_in_spt", "wake")


def in_sleep_window(timestamps, tso_start, tso_end, *, epoch_length_s) -> np.ndarray:
    """Whether each epoch lies in its night's sleep window: its span overlaps it.

    The one definition, used by :func:`stage_sleep` and by
    ``sleep_episodes.aggregate_sleep_episodes``, so the epochs a night counts
    are exactly the epochs staged in its window. An epoch ``[t, t + L)``
    overlaps the window ``[tso_start, tso_end)`` when ``t + L > tso_start``
    and ``t < tso_end``: the epoch holding onset and the one holding wake time
    are both in, as skdh's own minutes holding them are scored; an epoch that
    ends exactly at onset, or starts exactly at wake time, is out.

    Parameters
    ----------
    timestamps : array-like of datetime64
        Epoch start times.
    tso_start, tso_end : array-like of datetime64
        The window of the night each epoch belongs to, aligned with
        ``timestamps``; ``NaT`` where the epoch's day window has no detected
        window.
    epoch_length_s : int or array-like of int
        The epochs' length in seconds, one value or one per epoch. No default:
        it decides which epochs the window's edges take.

    Returns
    -------
    numpy.ndarray
        ``True`` where the epoch's span overlaps the window; ``False`` where
        either bound is ``NaT``.
    """
    ts = pd.Series(pd.to_datetime(np.asarray(timestamps))).astype("datetime64[ns]")
    start = pd.Series(pd.to_datetime(np.asarray(tso_start))).astype("datetime64[ns]")
    end = pd.Series(pd.to_datetime(np.asarray(tso_end))).astype("datetime64[ns]")
    length = pd.to_timedelta(np.broadcast_to(np.asarray(epoch_length_s), len(ts)), unit="s")
    return ((ts + length > start) & (ts < end)).to_numpy(dtype=bool)


def stage_sleep(
    epochs: pd.DataFrame,
    nightly: pd.DataFrame,
    minute_sleep: pd.DataFrame,
) -> pd.DataFrame:
    """Label each epoch's ``sleep_stage`` from HDCZA output.

    Parameters
    ----------
    epochs : pd.DataFrame
        A single subject's canonical epoch-level table (``epoching.py``
        output) -- single ``participant_id``, any ``epoch_length_s``.
    nightly : pd.DataFrame
        ``sleep_window.detect_sleep()``'s ``"nightly"`` output for the same
        subject's raw signal -- must include ``day_start_timestamp``,
        ``day_end_timestamp`` (skdh-formatted strings or datetimes),
        ``day_n``, and ``tso_start``/``tso_end`` (``NaT`` on a night with no
        detected window), which decide the epochs in the window
        (:func:`in_sleep_window`).
    minute_sleep : pd.DataFrame
        ``sleep_window.detect_sleep()``'s ``"minute_sleep"`` output for the
        same subject -- ``day_n``, ``timestamp`` (the exact time skdh's
        minute starts, rounded to the minute here), ``asleep`` (bool). May be
        empty if no night had a detected TSO.

    Returns
    -------
    pd.DataFrame
        ``epochs`` with ``sleep_stage`` populated, cast to
        ``schema.py``'s ``EPOCH_COLUMNS``/``EPOCH_DTYPES``. Row order matches
        the input ``epochs``, regardless of its own sort order.

    Raises
    ------
    ValueError
        If ``epochs`` spans more than one ``participant_id``, or if ``nightly``
        has windows and any epoch's ``timestamp`` falls outside every one of
        them -- see this module's docstring for why that's treated as a bug
        rather than silently degraded. An **empty** ``nightly`` is not that
        case: HDCZA examined no day window at all, so every epoch's
        ``sleep_stage`` is ``<NA>`` and nothing raises.
    """
    if epochs["participant_id"].nunique() > 1:
        raise ValueError("stage_sleep operates on a single subject's epochs at a time")

    if nightly.empty:
        # HDCZA ran and found no day window long enough to examine -- skdh's
        # `Sleep` skips any window under `min_day_hours` (6 h), so a short
        # deployment, or one straddling noon in two short halves, yields no
        # nightly row at all. That is different from "every window in `nightly`
        # misses this epoch", which the raise below treats as mismatched
        # inputs. No window was examined, so no epoch has a trustworthy label:
        # every one gets <NA>, the same value a non-worn epoch gets, and the
        # interval table carries no night. Raising here would cost
        # `extract_epochs` the whole participant, other deployments included.
        staged = epochs.copy()
        staged["sleep_stage"] = pd.array([pd.NA] * len(staged), dtype="string")
        return staged[EPOCH_COLUMNS].astype(EPOCH_DTYPES)

    # skdh's own "Day Start/End Timestamp" strings carry microsecond
    # precision (%f), which pd.to_datetime infers as datetime64[us] --
    # normalize to [ns] to match epochs["timestamp"]'s dtype (schema.py),
    # since merge_asof requires matching key dtypes on both sides.
    nightly = nightly.copy()
    nightly["day_start_timestamp"] = pd.to_datetime(
        nightly["day_start_timestamp"]
    ).astype("datetime64[ns]")
    nightly["day_end_timestamp"] = pd.to_datetime(
        nightly["day_end_timestamp"]
    ).astype("datetime64[ns]")
    nightly = nightly.sort_values("day_start_timestamp").reset_index(drop=True)

    # Extend the very first/last day's boundary outward -- see this module's
    # docstring for why a clock-aligned edge epoch can otherwise floor/ceil
    # to just outside skdh's sample-snapped day_start/day_end_timestamp.
    if len(nightly) > 0:
        nightly.loc[nightly.index[0], "day_start_timestamp"] = pd.Timestamp.min
        nightly.loc[nightly.index[-1], "day_end_timestamp"] = pd.Timestamp.max

    # merge_asof requires both sides sorted on the join key -- sort a copy and
    # scatter results back via `order` so the returned frame keeps the
    # caller's original row order regardless of whether `epochs` came in
    # already sorted.
    order = np.argsort(epochs["timestamp"].to_numpy(), kind="stable")
    sorted_timestamps = epochs["timestamp"].to_numpy()[order]

    matched = pd.merge_asof(
        pd.DataFrame({"timestamp": sorted_timestamps}),
        nightly[["day_n", "day_start_timestamp", "day_end_timestamp"]],
        left_on="timestamp",
        right_on="day_start_timestamp",
        direction="backward",
    )

    uncovered = matched["day_n"].isna() | (
        matched["timestamp"] >= matched["day_end_timestamp"]
    )
    if uncovered.any():
        bad_timestamp = matched.loc[uncovered, "timestamp"].iloc[0]
        raise ValueError(
            f"epoch timestamp {bad_timestamp} is not covered by any nightly day "
            "window -- the day windows tile the full recording "
            "(sleep_window.meet_day_windows), so this indicates `epochs` and "
            "`nightly` come from different signals"
        )

    day_n = matched["day_n"].astype("int64")
    epoch_minute = pd.Series(sorted_timestamps).dt.floor("min")
    minute_key = pd.DataFrame({"day_n": day_n, "minute": epoch_minute})
    # minute_sleep's own timestamps are the exact time of the sample skdh's
    # minute starts at -- e.g. "00:26:59.989", whose data runs to
    # 00:27:59.989. ROUNDED, not floored: the label belongs to the minute its
    # data covers (00:27), and flooring would put every label one minute early
    # in any session whose day windows start just before noon. Why
    # rounding is exact: this module's docstring. A stamp on the half minute
    # rounds UP: pandas' `.dt.round` rounds ties half-to-even, which maps two
    # consecutive :30.000 stamps onto one minute (a session whose first sample
    # fell on a half minute) and broke the join below.
    # Adding 30 s and flooring is monotonic, so no two stamps a minute apart
    # can collide, and it gives every other stamp what rounding gives.
    # The 30 s is given with a unit, not as `seconds=30`: pandas 2.3's keyword
    # form builds a NumPy timedelta with no unit, which NumPy 2.5 deprecates.
    minute_lookup = minute_sleep[["day_n", "timestamp", "asleep"]].rename(
        columns={"timestamp": "minute"}
    )
    minute_lookup["minute"] = (
        minute_lookup["minute"] + pd.Timedelta(30, unit="s")
    ).dt.floor("min")
    minute_lookup = minute_lookup.astype(
        {"day_n": "int64", "minute": "datetime64[ns]", "asleep": "boolean"}
    )
    joined = minute_key.merge(
        minute_lookup, on=["day_n", "minute"], how="left", validate="m:1"
    )

    # In the window on the clock (in_sleep_window), and labelled by a
    # Cole-Kripke minute; minute_sleep carries the minutes either edge of the
    # window needs, so in real data every epoch in the window has one.
    windows = nightly.set_index("day_n")
    in_window = in_sleep_window(
        sorted_timestamps,
        day_n.map(windows["tso_start"]),
        day_n.map(windows["tso_end"]),
        epoch_length_s=epochs["epoch_length_s"].to_numpy()[order],
    ) & joined["asleep"].notna().to_numpy()
    is_asleep = joined["asleep"].fillna(False).to_numpy(dtype=bool)

    sleep_stage_sorted = np.where(
        in_window & is_asleep,
        "asleep",
        np.where(in_window, "awake_in_spt", "wake"),
    ).astype(object)

    # `.fillna(False)` before the cast: `wear_flag` is nullable and
    # `to_numpy(dtype=bool)` raises on <NA>. The accelerometer path never
    # produces one -- raw signal always determines wear -- but this function is
    # source-neutral in principle, and a sleep stage asserted over an epoch
    # whose wear is unknown would be exactly the fabrication the null exists to
    # prevent, so undetermined is treated as not-worn and the stage is nulled.
    wear_flag_sorted = epochs["wear_flag"].fillna(False).to_numpy(dtype=bool)[order]
    sleep_stage_sorted[~wear_flag_sorted] = None

    sleep_stage = np.empty(len(epochs), dtype=object)
    sleep_stage[order] = sleep_stage_sorted

    epochs = epochs.copy()
    epochs["sleep_stage"] = pd.array(sleep_stage, dtype="string")

    return epochs[EPOCH_COLUMNS].astype(EPOCH_DTYPES)
