#!/usr/bin/env python
"""
Preprocess an Empatica EmbracePlus root end to end: the segment index -> the canonical tables.

**This script stops at the canonical tables.** It produces the representation of
the data and nothing downstream of it; the derived tables live behind
``--with-features`` for when you want them.

    index -> fetch() -> adapt() -> accelerometer pipeline -> CONFORMANCE GATE
        -> epochs @60s ------------> wearables/epochs/epoch_60s.parquet
        -> epochs @3600s -----------> wearables/epochs/epoch_3600s.parquet
        -> intervals (one row/night) -> wearables/intervals.parquet
        -> daily (one row/day) ------> wearables/daily.parquet

Deliberately the same shape as ``riseup.run.e4``, because it is the same
pipeline over the same vendor's other device: the sensor routes are
dataset-agnostic and everything EmbracePlus-specific lives behind
``dataset="eplus"`` in the adapter. Read the two side by side.

Five things this script does that ``riseup.run.e4`` does differently
---------------------------------------------------------------------

1. **It never lists the root.** ``fetch()`` reads ``cache/deployments.parquet``
   and ``cache/segments.parquet`` -- the index ``riseup.run.eplus_materialize``
   built -- and the cohort is every deployment the index reconciled as
   ``matched``. A STALE index (a different cut, a re-cast participants file, a
   root whose file count changed) is refused unless ``--allow-stale-index``.
2. **The session is the deployment, not the visit code.** The canonical
   ``session_id`` is ``<code>-<serial suffix>-<UTC start>``; the study's
   ``session_id`` is the visit code and stays in the supplied file. The
   deployment table is the bridge, and each deployment's visit rides on its
   QC sidecar.
3. **Two value flags are required with no default.** ``--min-block-s`` drops
   every ~30-minute block shorter than it (the device's shutdown flush writes
   a few very short blocks, at implausible rates; 60 s removes them with a wide
   margin); it decides which samples exist. And
   ``--max-gap-days`` with ``--with-features``, as on E4.
4. **It gates on the index's measured duration** (``--min-session-hours``, 6 h
   by default: the sleep detector's own minimum day), so the gate costs no
   decode.
5. **There is no timezone.** Each file carries a UTC offset and the adapter
   builds the local axis from it; a deployment whose offset decreases between
   files (a DST fall-back, or a westward flight) is refused and named on the
   QC record. The DST criterion downstream cannot run, and the feature store's
   ``config.json`` records the offsets seen rather than a zone.

**A refusal is recorded; a crash holds the store.** The batch loop is
``io/batch_run.run_batches``, shared with the Axivity and E4 runners. A participant
whose every deployment the adapter refuses is named in the output and in the
reconciliation file, and the store still completes. A participant that *crashes*
leaves its whole batch unwritten and the store pending: fix the cause and re-run
without ``--overwrite`` to retry exactly those batches (if the fix installs or changes
riseup, scikit-digital-health or NeuroKit2, whose versions the build records, the resume is
refused: rebuild with ``--overwrite``).

Also written, alongside the tables but not as one of them:

    <data-root>/wearables/qc/<participant_id>_qc_summary.json
        Per-*recording* QC, plus every deployment's adapter sidecar (blocks
        dropped, offsets, the temperature hold, refusals).

    <data-root>/wearables/qc/eplus_deployment_reconciliation.json
        The index's reconciliation and this run's duration gate, both
        directions, never netted.

The sessions table
------------------
One device per person at a time: before any signal is read, two deployments
of one participant that overlap in time are refused
(``datasets/eplus/sessions.refuse_overlapping_recordings``); the run never
chooses between them, and the study keeps one of the two visit rows in its
participants file.

The store's sessions are deployments and the participants file is keyed by
visit, so the store also records which visit row each deployment came from:
``wearables/sessions.parquet`` (``schema.SESSIONS_COLUMNS``, an optional
canonical table), written with
the other tables in every batch (``datasets/eplus/sessions.session_rows``, read
back from the index's join), every deployment the run will process mapped
before any signal is read, so a participants file the index cannot map is
refused in seconds. A store built before the table existed gets it from
``--backfill-sessions``, which reads the coverage table, the index and the
participants file, and no signal (and so takes no ``--reconcile-only``,
``--participants``, ``--limit`` or ``--with-features``)::

    python -m riseup.run.eplus --data-root <root> --backfill-sessions

``--data-root`` is required, as it is by every pathway runner: a default would
name a folder of the repository, which an installed copy does not have.

Usage:
    python -m riseup.run.eplus --data-root <root> --min-block-s 60 --reconcile-only
    python -m riseup.run.eplus --data-root <root> --min-block-s 60 --participants ABC_012 --overwrite
    python -m riseup.run.eplus --data-root <root> --min-block-s 60 --overwrite
    python -m riseup.run.eplus --data-root <root> --min-block-s 60 --overwrite --with-features --max-gap-days 0 --cosinor-transform log_mg_plus_1
    python -m riseup.run.eplus --data-root <root> --backfill-sessions
"""

import argparse
import functools
import json
import sys
import typing as t
import warnings
from pathlib import Path

import pandas as pd

from riseup.run import _entry
from riseup.preprocessing import extract_canonical_tables
from riseup.preprocessing.datasets import get_root_check
from riseup.preprocessing.datasets.eplus import fetch as eplus_fetch
from riseup.preprocessing.datasets.eplus import materialize
from riseup.preprocessing.datasets.eplus import sessions as eplus_sessions
from riseup.preprocessing import build_cost
from riseup.preprocessing.io import batch_run, budget, canonical, run_marker
from riseup.preprocessing.io import features as features_io
from riseup.preprocessing.io import qc_summary
from riseup.preprocessing import schema
from riseup.preprocessing.schema import (
    ALLOWED_EPOCH_LENGTHS_S,
    ALLOWED_RAW_ACC_EPOCH_LENGTHS_S,
)
from riseup.preprocessing.sensors import bvp as bvp_pipeline
from riseup.preprocessing.sensors import eda as eda_pipeline
from riseup.preprocessing.tables import participants as participants_table
from riseup.preprocessing.tables import sessions as sessions_table
from riseup.preprocessing.sensors_extraction import (
    ACCELEROMETER_SWEEP_RULES,
    extract_subject_features,
)
from riseup.preprocessing.tables.daily import (
    DEFAULT_MIN_VALID_HOURS_PER_DAY,
    DEFAULT_MIN_WEAR_FRACTION_PER_HOUR,
)
from riseup.preprocessing.tables.epochs import NO_AGGREGATE
from riseup.preprocessing.windowing import classical
from riseup.preprocessing.windowing.features.circadian import cosinor

#: Same choice as riseup.run.e4, for the same reason: no steps, no vendor HR on
#: this path, so ENMO feeds daily validity and the sweep.
DEFAULT_SIGNAL_COLUMN = "enmo"

#: skdh's default is 72 h; an EmbracePlus deployment often lasts about two days.
DEFAULT_CALIBRATION_MIN_HOURS = 24.0

#: `skdh.sleep.Sleep`'s own `min_day_hours`: below it a deployment yields no
#: nightly row and staging rejects its epochs (see riseup.run.e4 for the account).
#: Read off the index's measured `duration_h`, so the gate costs no decode.
DEFAULT_MIN_SESSION_HOURS = 6.0

#: Name of the reconciliation diagnostic inside the QC directory; defined with the
#: pathway (``datasets.eplus.fetch``) and re-exported here.
RECONCILIATION_NAME = eplus_fetch.RECONCILIATION_NAME


# --- reconciliation ----------------------------------------------------------


def reconciliation_path(data_root: Path) -> Path:
    """Inside the store's ``qc/``: only interpretable next to the tables."""
    return canonical.qc_dir(data_root) / RECONCILIATION_NAME


def write_reconciliation(data_root: Path, report: dict) -> Path:
    path = reconciliation_path(data_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8", newline="\n")
    return path


def format_reconciliation(report: dict) -> str:
    """The end-of-run summary. Every state named, nothing netted."""
    lines = [f"  deployments in the index        {report['n_deployments']:>5}"]
    for state, row in report["per_state"].items():
        lines.append(
            f"    {state:<17}            {row['n_deployments']:>5}  "
            f"{budget.human(row['n_bytes']):>10}  {row['hours']:>9.1f} h"
        )
    lines += [
        f"    matched but shorter than {report['min_session_hours']:g} h"
        f"{'':>3}{len(report['too_short']):>5}",
        f"  USABLE deployments              {len(report['usable']):>5}"
        f"  across {report['n_participants_usable']} participants",
    ]
    return "\n".join(lines)



# --- per participant ---------------------------------------------------------


def process_subject(
    data_root: Path,
    subject_id: str,
    *,
    deployments: pd.DataFrame,
    segments: pd.DataFrame,
    min_block_s: float,
    min_session_hours: float,
    source: str | None,
    epoch_length_s: int,
    metrics: tuple[str, ...],
    wear_method: str,
    day_window: tuple[int, int],
    resample_hz: float | str | None,
    calibration_min_hours: float,
    signal_column: str,
    aggregate_to: int | None,
    min_wear_fraction_per_hour: float,
    min_valid_hours_per_day: int,
    sensors: tuple[str, ...],
    eda_kwargs: dict,
    bvp_kwargs: dict,
    skin_temperature_range_c: tuple[float, float],
) -> dict:
    """One participant, Avro to their share of every canonical table."""
    return extract_canonical_tables(
        data_root,
        subject_id,
        participant_id=subject_id,
        dataset="eplus",
        signal_column=signal_column,
        min_wear_fraction_per_hour=min_wear_fraction_per_hour,
        min_valid_hours_per_day=min_valid_hours_per_day,
        aggregate_to=aggregate_to,
        source=source,
        fetch_kwargs={
            "min_block_s": min_block_s,
            "min_session_hours": min_session_hours,
            "deployments": deployments,
            "segments": segments,
            "progress": False,
        },
        epoch_length_s=epoch_length_s,
        metrics=metrics,
        wear_method=wear_method,
        day_window=day_window,
        resample_hz=resample_hz,
        calibration_kwargs={"min_hours": calibration_min_hours},
        sensors=sensors,
        eda_kwargs=eda_kwargs,
        bvp_kwargs=bvp_kwargs,
        # The EmbracePlus thermopile reads SKIN temperature (31-35 C worn,
        # 20-25 unworn), so the accelerometer's wear verdict is cross-checked
        # against it, as on the E4. Counts land in the QC JSON; wear_flag is
        # untouched.
        skin_temperature_range_c=skin_temperature_range_c,
    )


# --- per-recording QC --------------------------------------------------------


def summarise_adapter(adapter_sessions: list[dict]) -> dict:
    """What the adapter refused and dropped, across a participant's deployments.

    The per-deployment detail stays on ``adapter_sessions``; this is the
    scalar view a reader scanning a cohort's QC files wants first.
    """
    refused = [s for s in adapter_sessions if s.get("Refused")]
    dropped: dict[str, int] = {}
    for s in adapter_sessions:
        for stream, n in (s.get("NBlocksDropped") or {}).items():
            dropped[stream] = dropped.get(stream, 0) + int(n)
    return {
        "n_deployments": len(adapter_sessions),
        "n_deployments_refused": len(refused),
        "refused": [{"deployment_id": s["DeploymentId"], "reason": s["Refused"]} for s in refused],
        "n_blocks_dropped": dropped,
        "utc_offsets_s": sorted({int(o) for s in adapter_sessions for o in s.get("UtcOffsetsS", [])}),
    }



def qc_extra(subject: dict) -> dict:
    """The EmbracePlus facts the shared QC record has no key for: every deployment's
    adapter sidecar, their roll-up, which pipelines ran, and the modality roll-up."""
    provenance = subject["provenance"]
    adapter_sessions = provenance["adapter_sessions"]
    return {
        "adapter_sessions": adapter_sessions,
        "adapter": summarise_adapter(adapter_sessions),
        "sensors": provenance["sensors"],
        "modalities": qc_summary.summarise_modalities(provenance["sessions"]),
    }


def describe(subject: dict, features: dict | None) -> list[str]:
    """How many deployments adapted, and each refused one with its reason."""
    adapter = summarise_adapter(subject["provenance"]["adapter_sessions"])
    lines = [
        f"{adapter['n_deployments'] - adapter['n_deployments_refused']}/"
        f"{adapter['n_deployments']} deployments adapted"
    ]
    lines += [f"refused {item['deployment_id']}: {item['reason']}" for item in adapter["refused"]]
    return lines


# --- orchestration -----------------------------------------------------------


#: The optional canonical tables this pathway writes (``canonical.OPTIONAL_TABLES``).
OPTIONAL_TABLES: tuple[str, ...] = ("sessions",)


def backfill_sessions(root: Path, deployments: pd.DataFrame, args: argparse.Namespace) -> int:
    """``--backfill-sessions``: the store's sessions table, for a store built before it existed.

    Reads the store's sessions (``tables/sessions.read_store_sessions``, every
    coverage table, priced), the index's deployments and the participants file
    -- no signal -- and writes ``wearables/sessions.parquet`` in the store's
    single-file layout, holding the dataset's run marker. The rows are
    ``datasets/eplus/sessions.session_rows``, the same the build writes, and
    they must pass ``tables/sessions.check_sessions`` before anything is
    written. A table already there is refused without ``--overwrite``; a store
    that is not finished (an epochs table not complete or still sharded, or a
    coverage table not complete, which the reader refuses) is refused.
    """
    lengths = canonical.available_epoch_lengths(root)
    if not lengths:
        print(f"error: {root} holds no epochs table: there is no store to give a sessions table", file=sys.stderr)
        return 1
    unfinished = [f"epochs at {e} s ({state})" for e in lengths
                  if (state := canonical.canonical_table_state(root, "epochs", epoch_length_s=e)) != canonical.STATE_COMPLETE]
    sharded = [e for e in lengths if canonical.read_shard_index(root, "epochs", epoch_length_s=e) is not None]
    if unfinished or sharded:
        print("error: the store is not a finished single-file store ("
              + ", ".join(unfinished + [f"epochs at {e} s still sharded" for e in sharded])
              + "): finish its build (python -m riseup.run.eplus --data-root <root> --min-block-s ...), which writes the "
              "sessions table itself", file=sys.stderr)
        return 1
    state = sessions_table.sessions_state(root)
    if state == canonical.STATE_COMPLETE and not args.overwrite:
        print(f"\n{canonical.wearables_dir(root)} already holds a sessions table. Pass --overwrite to replace it.")
        return _entry.EXIT_ALREADY_COMPLETE
    if state in (canonical.STATE_PARTIAL, canonical.STATE_STALE):
        print(f"error: the store's sessions table is {state}: a build is writing it", file=sys.stderr)
        return 1
    try:
        store = sessions_table.read_store_sessions(root, epoch_lengths=lengths)
    except sessions_table.CoverageNotComplete as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 1
    except ValueError as exc:  # over the byte budget
        print(exc, file=sys.stderr)
        return 2
    try:
        people = participants_table.read_participants(root)
        participants_table.assert_participants(people)
        eplus_sessions.refuse_overlapping_recordings(deployments, store)
        rows = eplus_sessions.session_rows(deployments, people, store)
    except (FileNotFoundError, ValueError) as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 1
    problems = sessions_table.check_sessions(rows, coverage=store, participants=people)
    if problems:
        print("REFUSED: the sessions table would not describe this store:\n  - " + "\n  - ".join(problems),
              file=sys.stderr)
        return 1
    if args.dry_run:
        print(f"\n  would write {len(rows):,} session(s) of "
              f"{int(rows['participant_id'].nunique()):,} participant(s) to "
              f"{canonical.canonical_path(root, 'sessions')}. Nothing was written.")
        return 0
    with run_marker.hold(root, command=_entry.command_line("eplus")):
        written = canonical.write_canonical_tables({"sessions": rows}, root, overwrite=args.overwrite)
    print(f"\n  sessions         -> {written['sessions']} ({len(rows):,} session(s) of "
          f"{int(rows['participant_id'].nunique()):,} participant(s), each "
          "mapped to its visit row)")
    return 0


def _process(participant: str, *, data_root: Path, participants: pd.DataFrame, **settings: t.Any) -> dict:
    """:func:`process_subject` for one participant, with the run's settings bound by ``functools.partial``, and the
    participant's rows of the sessions table (``eplus_sessions.session_rows``).

    A module-level function, so a build on several cores can send it to its worker processes
    (``io/batch_run.run_batches``' ``workers``). ``process_subject`` is looked up when called, so a test can
    substitute it.
    """
    subject = process_subject(data_root, participant, **settings)
    subject["sessions"] = eplus_sessions.session_rows(settings["deployments"], participants, subject["epochs"])
    return subject


def run(args: argparse.Namespace) -> int:
    """Drive the whole run. Returns a process exit code."""
    if args.batch_size < 1:
        print(f"--batch-size must be >= 1, got {args.batch_size}", file=sys.stderr)
        return 2
    if args.min_block_s is not None and args.min_block_s <= 0:
        print(f"--min-block-s must be positive, got {args.min_block_s}", file=sys.stderr)
        return 2
    if args.with_features and args.max_gap_days is None:
        print(
            "--with-features requires --max-gap-days: the longest run of missing days a\n"
            "window may bridge. Cohort-specific, no default. EmbracePlus coverage blocks\n"
            "are deployment-defined, so 0 is the natural value for this cohort.",
            file=sys.stderr,
        )
        return 2
    # The cosinor transform decides what the circadian values mean, so it is
    # stated rather than defaulted, and one whose unit the swept column does
    # not have is refused here -- before any work -- rather than by every
    # participant's sweep in turn.
    if args.with_features:
        if args.cosinor_transform is None:
            print(
                "--with-features requires --cosinor-transform: log_mg_plus_1 for enmo, "
                "log1p for a count, or raw. No default -- it decides what the circadian "
                "values mean.",
                file=sys.stderr,
            )
            return 2
        try:
            cosinor.check_transform_applies(args.cosinor_transform, args.signal_column)
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
    root = Path(args.data_root)
    if not root.is_dir():
        print(f"error: no such data root: {root}", file=sys.stderr)
        return 2

    # The input gate before anything is read: every reason this root does not
    # fit the pathway, named at once, rather than one per crash.
    compliance = get_root_check("eplus")(root)
    print(compliance.format())
    if not compliance.ok:
        return 1

    # The index first and unconditionally: it is what decides which
    # deployments exist to process, and a stale one describes a root that has
    # since changed.
    try:
        deployments, segments = eplus_fetch.read_index(root)
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    status, reason = materialize.status(root, inv=materialize.inventory(root), check_participants=True)
    print(f"\nSegment index at {root / materialize.CACHE_DIR}: {status.value} -- {reason}")
    if status is materialize.Status.STALE and not args.allow_stale_index:
        print(
            "\nREFUSING TO RUN on a stale index: rebuild it with "
            f"python -m riseup.run.eplus_materialize --data-root {root} --overwrite (with the settings it was built "
            "with), or pass --allow-stale-index "
            "to adapt what the index describes anyway.",
            file=sys.stderr,
        )
        return 1

    if args.backfill_sessions:
        return backfill_sessions(root, deployments, args)

    report = eplus_fetch.deployment_report(
        root, min_session_hours=args.min_session_hours, deployments=deployments
    )
    print(f"\nDeployment reconciliation at {root}:")
    print(format_reconciliation(report))
    report["index_status"] = status.value
    report["min_block_s"] = float(args.min_block_s)

    if args.reconcile_only:
        path = write_reconciliation(root, report)
        print(f"\n  wrote {path}\n  Nothing else was read or written.")
        return 0

    subjects = args.participants or report["participants_usable"]
    if not subjects:
        print(f"\nNo usable participant under {root}. Nothing to do.")
        return 1
    if args.limit is not None:
        subjects = subjects[: args.limit]

    aggregate_to = None if args.aggregate_to == NO_AGGREGATE else int(args.aggregate_to)
    resolutions = batch_run.epoch_resolutions(args.epoch_length_s, aggregate_to)

    resuming = batch_run.store_is_partial(root, resolutions, OPTIONAL_TABLES)
    if not resuming and batch_run.store_is_complete(root, args.epoch_length_s) and not args.overwrite:
        print(
            f"\n{canonical.table_dir(root, 'epochs')} already holds a "
            f"{args.epoch_length_s}s epoch table. "
            + _entry.already_complete_words(root, subjects, recorded="participants", unrecorded=["--limit"])
        )
        return _entry.EXIT_ALREADY_COMPLETE

    if (args.participants or args.limit is not None) and args.overwrite:
        warnings.warn(
            f"the canonical store will be REPLACED by these {len(subjects)} "
            f"participant(s) only. The store is dataset-level; rerun without "
            "--participants/--limit to rebuild it whole.",
            UserWarning,
            stacklevel=1,
        )

    usable = eplus_fetch.usable_deployments(
        root, min_session_hours=args.min_session_hours, deployments=deployments
    )
    chosen = usable[usable["participant_id"].astype(str).isin(subjects)]
    # Before any signal is read, every deployment this run will process is held to the rule of one
    # device per person at a time (two recordings of one person overlapping in time are refused, and
    # the run never chooses between them), then mapped to the visit row it came from, read back from
    # the index's join (the store's sessions table), so a participants file the index
    # cannot map (two rows of one participant, code and day) is refused now, not after a
    # participant's processing. Each participant's own rows are mapped again from its epochs, below,
    # since a refused deployment writes none.
    participants = participants_table.read_participants(root)
    processed = chosen[["participant_id", "deployment_id"]].rename(columns={"deployment_id": schema.SESSION_COLUMN})
    try:
        eplus_sessions.refuse_overlapping_recordings(deployments, processed)
    except ValueError as exc:
        print(f"REFUSED: {exc}", file=sys.stderr)
        return 1
    try:
        eplus_sessions.session_rows(deployments, participants, processed)
    except ValueError as exc:
        print(f"REFUSED: the store's sessions table cannot be written: {exc}", file=sys.stderr)
        return 1

    if args.dry_run:
        print(f"\n  would process {len(subjects)} participant(s), {len(chosen)} deployment(s):")
        print(f"    {', '.join(subjects)}")
        print(
            f"  would decode {budget.human(int(chosen['n_bytes'].sum()))} of Avro "
            f"({chosen['duration_h'].sum():.0f} h of signal)"
        )
        print(f"  would write to {canonical.wearables_dir(root)}")
        print("  Nothing was read or written.")
        return 0

    sensors = tuple(args.sensors)
    eda_kwargs = {
        "eda_range_us": tuple(args.eda_range_us),
        "max_slew_us_per_s": args.eda_max_slew,
        "temperature_range_c": tuple(args.eda_temperature_range_c),
        "dilation_s": args.eda_dilation_s,
        "min_segment_s": args.min_eda_segment_s,
        "max_gap_s": args.eda_max_gap_s,
        "scr_amplitude_min_us": args.scr_amplitude_min_us,
        "min_eda_coverage": args.min_eda_coverage,
    }
    bvp_kwargs = {
        "hr_range_bpm": tuple(args.hr_range_bpm),
        "compute_quality": not args.no_bvp_quality,
        "compute_prv": not args.no_prv,
        "prv_kwargs": {
            "window_length_s": args.prv_window_length_s,
            "min_window_quality": (
                args.prv_min_window_quality if args.prv_min_window_quality > 0 else None
            ),
        },
    }

    plan = canonical.plan_shards(subjects, persons_per_shard=args.batch_size)

    sweep = feature_slug = feature_config = None
    if args.with_features:
        feature_slug = features_io.config_slug(
            epoch_length_s=args.epoch_length_s,
            length=args.window_length,
            step_size=args.window_step_size,
            signal_column=args.signal_column,
        )
        feature_config = features_io.store_config(
            epoch_length_s=args.epoch_length_s,
            length=args.window_length,
            step_size=args.window_step_size,
            signal_column=args.signal_column,
            min_wear_fraction_per_hour=args.min_wear_fraction_per_hour,
            min_valid_hours_per_day=args.min_valid_hours_per_day,
            min_valid_days_per_window=args.min_valid_days_per_window,
            min_populated_profile_bins=args.min_populated_profile_bins,
            cosinor_transform=args.cosinor_transform,
            max_gap_days=args.max_gap_days,
            **ACCELEROMETER_SWEEP_RULES,
            # No zone on this cohort: the per-file UTC offsets the index measured
            # are recorded instead, as provenance (extra keys are never compared).
            timezone=None,
            utc_offsets_s=sorted(
                {int(v) for cell in deployments["timezone_offsets_s"] for v in str(cell).split(";")}
            ),
            min_block_s=float(args.min_block_s),
            deployment_regime=canonical.dataset_deployment_regime(root),
        )
        sweep = functools.partial(
            extract_subject_features,
            signal_column=args.signal_column,
            length=args.window_length,
            step_size=args.window_step_size,
            max_gap_days=args.max_gap_days,
            cosinor_transform=args.cosinor_transform,
            min_wear_fraction_per_hour=args.min_wear_fraction_per_hour,
            min_valid_hours_per_day=args.min_valid_hours_per_day,
            min_valid_days_per_window=args.min_valid_days_per_window,
            min_populated_profile_bins=args.min_populated_profile_bins,
        )

    process = functools.partial(
        _process,
        data_root=root,
        participants=participants,
        deployments=deployments,
        segments=segments,
        min_block_s=args.min_block_s,
        min_session_hours=args.min_session_hours,
        source=args.source,
        epoch_length_s=args.epoch_length_s,
        metrics=tuple(args.metrics),
        wear_method=args.wear_method,
        day_window=(args.day_window_base, args.day_window_period),
        resample_hz=args.resample_hz,
        calibration_min_hours=args.calibration_min_hours,
        sensors=sensors,
        eda_kwargs=eda_kwargs,
        bvp_kwargs=bvp_kwargs,
        skin_temperature_range_c=tuple(args.eda_temperature_range_c),
        signal_column=args.signal_column,
        aggregate_to=aggregate_to,
        min_wear_fraction_per_hour=args.min_wear_fraction_per_hour,
        min_valid_hours_per_day=args.min_valid_hours_per_day,
    )

    result = batch_run.run_batches(
        root,
        plan,
        process=process,
        epoch_length_s=args.epoch_length_s,
        aggregate_to=aggregate_to,
        overwrite=args.overwrite,
        command=_entry.command_line('eplus'),
        build_settings=_entry.build_settings('eplus', args, **_index_settings(root)),
        workers=args.workers,
        # Fewer at once beside the largest recordings, so a build fits in the memory free (build_cost).
        memory_bytes=(build_cost.memory_for_build(root, "eplus", vars(args))
                      if args.workers > 1 else None),
        sweep=sweep,
        feature_slug=feature_slug,
        feature_config=feature_config,
        qc_extra=qc_extra,
        describe=describe,
        desc="Preprocessing EmbracePlus (batches)",
        optional_tables=OPTIONAL_TABLES,
    )
    batch_run.print_result(result, root)
    _entry.report_batches(result)
    # A refusal is a decision about a participant the reconciliation counted as
    # usable, so it is recorded beside that count, for the run that wrote the file.
    report["participants_refused"] = [
        {"participant_id": participant, "reason": reason} for participant, reason in result.refused
    ]
    print(f"  reconciliation   -> {write_reconciliation(root, report)}")
    batch_run.report_participants_file(root)
    return result.exit_code


def _index_settings(root: Path) -> dict:
    """The segment index's own settings, which decide the deployments a build reads: for its record."""
    manifest = materialize.read_manifest(root) or {}
    return {"index_gap_hours": manifest.get("gap_hours"),
            "index_join_tolerance_days": manifest.get("join_tolerance_days")}


def build_parser(*, backfill_sessions: bool = False) -> argparse.ArgumentParser:
    """The runner's command line, one definition: the dashboard composes from it too.

    ``backfill_sessions`` builds it for ``--backfill-sessions``, which reads no
    signal and so takes no ``--min-block-s``; every other mode requires it.
    """
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data-root", type=_entry.dataset_root_path, required=True,
                   help="The dataset's folder (required): the one riseup.run.eplus_materialize indexed.")
    p.add_argument(
        "--min-block-s", type=float, required=not backfill_sessions,
        help="REQUIRED, no default (--backfill-sessions, which reads no signal, takes none). Every ~30-minute stream block shorter than this is "
        "dropped and counted. The device's shutdown flush writes a few very short blocks, so "
        "choose a value well below 30 minutes. "
        "It decides which samples exist, so it is stated rather than defaulted.",
    )
    p.add_argument(
        "--participants", nargs="*", default=None,
        help="Participant labels to process, e.g. ABC_012 0000-ZZZ_000. PARTICIPANT ids, "
        "not visit codes or deployment ids. Default: every participant with a usable "
        "matched deployment. " + _entry.SUBSET_STORE_HELP,
    )
    p.add_argument(
        "--source", default=None,
        help="Provenance string stamped on every canonical row. Default: derived by the "
        "adapter as <Acronym>_<deviceModel>, e.g. 'mystudy_EMBRACEPLUS'.",
    )
    p.add_argument(
        "--min-session-hours", type=float, default=DEFAULT_MIN_SESSION_HOURS,
        help=f"Exclude deployments shorter than this, from the index's own measured duration. "
        f"Default {DEFAULT_MIN_SESSION_HOURS:g} = skdh's Sleep(min_day_hours), the shortest day the "
        "sleep detector analyses: a shorter deployment would be kept with its movement epochs and "
        "no sleep detected. 0 disables.",
    )
    p.add_argument(
        "--allow-stale-index", action="store_true",
        help="Run even if the segment index reads STALE (a different cut or join, a re-cast "
        "participants file, or a root whose file count changed since the build).",
    )
    p.add_argument(
        "--calibration-min-hours", type=float, default=DEFAULT_CALIBRATION_MIN_HOURS,
        help=f"Autocalibration's minimum; skdh rounds it up to a whole multiple of 12, with 12 "
        f"the least. Default {DEFAULT_CALIBRATION_MIN_HOURS:g} rather than skdh's 72, because "
        "Empatica deployments are often about two days long and 72 would leave most uncalibrated.",
    )
    p.add_argument(
        "--epoch-length-s", type=int, default=60, choices=list(ALLOWED_RAW_ACC_EPOCH_LENGTHS_S),
        help="Raw-accelerometer epoch resolution.",
    )
    p.add_argument(
        "--aggregate-to", default="3600",
        choices=[*[str(v) for v in ALLOWED_EPOCH_LENGTHS_S], NO_AGGREGATE],
        help="Also write a coarser epoch table, produced by tables/epochs.aggregate_epochs(): enmo, "
        "hr_avg and eda_scl_mean are averaged over worn minutes only; temp_avg, eda_valid_fraction "
        "and bvp_quality_mean over every minute; n_valid_minutes records the worn minutes and "
        "wear_flag is re-derived from them at --min-wear-fraction-per-hour, so an hourly table "
        "carries the hourly values the sweep reads from the finer one. 'off' writes only the "
        "raw-epoched resolution.",
    )
    p.add_argument("--metrics", nargs="+", default=["enmo", "mad"], choices=["enmo", "mad"])
    eda_bvp = p.add_argument_group(
        "EDA and BVP",
        "The other two raw streams. Each runs at its OWN native rate (EDA 4 Hz, BVP 64 Hz) "
        "and is epoched onto the accelerometer's grid. Same flags as riseup.run.e4.",
    )
    eda_bvp.add_argument(
        "--sensors", nargs="+", default=["accelerometer", "eda", "bvp"],
        choices=["accelerometer", "eda", "bvp"],
        help="Which sensor pipelines to run. 'accelerometer' is mandatory: it owns the "
             "epoch grid, wear_flag and sleep_stage.",
    )
    eda_bvp.add_argument("--scr-amplitude-min-us", type=float, default=eda_pipeline.decompose.DEFAULT_SCR_AMPLITUDE_MIN_US)
    eda_bvp.add_argument("--min-eda-coverage", type=float, default=eda_pipeline.epoching.DEFAULT_MIN_EDA_COVERAGE)
    eda_bvp.add_argument("--eda-range-us", nargs=2, type=float, default=list(eda_pipeline.quality.DEFAULT_EDA_RANGE_US), metavar=("LOW", "HIGH"))
    eda_bvp.add_argument("--eda-max-slew", type=float, default=eda_pipeline.quality.DEFAULT_MAX_SLEW_US_PER_S)
    eda_bvp.add_argument(
        "--eda-temperature-range-c", nargs=2, type=float,
        default=list(eda_pipeline.quality.DEFAULT_TEMPERATURE_RANGE_C), metavar=("LOW", "HIGH"),
        help="Kleckner rule 3, and the skin band the accelerometer's wear verdict is "
        "cross-checked against (EmbracePlus records skin temperature).",
    )
    eda_bvp.add_argument("--eda-dilation-s", type=float, default=eda_pipeline.quality.DEFAULT_DILATION_S)
    eda_bvp.add_argument("--min-eda-segment-s", type=float, default=eda_pipeline.decompose.DEFAULT_MIN_SEGMENT_S)
    eda_bvp.add_argument(
        "--eda-max-gap-s", type=float, default=eda_pipeline.decompose.DEFAULT_MAX_GAP_S,
        help="Longest interval in the time axis still counted as continuous. A wider one is a RECORDING HOLE, and a valid span is cut there so the 0.05 Hz phasic high-pass never filters across it and manufactures a step response out of nothing recorded. Omit for 1.5 sampling intervals -- any genuine discontinuity. An EmbracePlus deployment is stitched from many blocks, so this acts here.",
    )
    eda_bvp.add_argument(
        "--hr-range-bpm", nargs=2, type=float, default=list(bvp_pipeline.beats.DEFAULT_HR_RANGE_BPM),
        metavar=("LOW", "HIGH"),
        help="Plausible instantaneous pulse rate, for hr_avg and nocturnal PRV alike: an interval "
        "implying a rate outside this is left out of hr_avg and becomes a gap in PRV's beat train. "
        "The PRV record in the QC JSON states it.",
    )
    eda_bvp.add_argument(
        "--no-bvp-quality", action="store_true",
        help="Skip the pulse-quality pass; while the PRV quality gate is on (above 0) this also leaves PRV empty.",
    )
    eda_bvp.add_argument("--prv-window-length-s", type=int, default=bvp_pipeline.prv.DEFAULT_WINDOW_LENGTH_S)
    eda_bvp.add_argument("--prv-min-window-quality", type=float, default=bvp_pipeline.prv.DEFAULT_MIN_WINDOW_QUALITY, help="0 disables the gate.")
    eda_bvp.add_argument("--no-prv", action="store_true")
    p.add_argument(
        "--wear-method", default="accel_threshold", choices=["accel_threshold", "detach"],
        help="Non-wear backend. The default van Hees SD+range rule (as in GGIR) judges from "
        "movement alone and suits any device. 'detach' (Vert et al. 2022) also reads skin "
        "temperature, which EmbracePlus records, and was built for such devices; its 26/30 C "
        "thresholds were set on another device (GENEActiv) and have not been checked on this one.",
    )
    p.add_argument(
        "--resample-hz", default="nominal",
        help="Grid for the uniform-clock re-grid before calibration. 'nominal' (default) is each "
        "deployment's own rate, measured from its blocks and snapped to the device's admissible "
        "settings (adapt.ADMISSIBLE_RATES_HZ); this is the step that resolves the "
        "one-to-five-sample overlaps at block boundaries. A number overrides it; 'off' disables it.",
    )
    p.add_argument(
        "--day-window-base", type=int, default=12,
        help="HDCZA day_window base: the hour (0-23) each 24-hour sleep-search window starts.",
    )
    p.add_argument(
        "--day-window-period", type=int, default=24,
        help="HDCZA day_window period, hours. Must be 24 (sleep_window.check_day_window).",
    )
    p.add_argument("--signal-column", default=DEFAULT_SIGNAL_COLUMN, help="Epoch column which --with-features sweeps.")
    p.add_argument(
        "--min-wear-fraction-per-hour", type=float, default=DEFAULT_MIN_WEAR_FRACTION_PER_HOUR,
        help="Share of an hour that must be worn for the hour to count as valid in daily, "
        "and for an epoch of the coarser table (--aggregate-to) to count as worn.",
    )
    p.add_argument(
        "--min-valid-hours-per-day", type=int, default=DEFAULT_MIN_VALID_HOURS_PER_DAY,
        help="Hours of wear time (worn epochs x epoch length) a day needs for daily's "
        "is_valid_day (GGIR's usual 16).",
    )
    p.add_argument(
        "--batch-size", type=int, default=5,
        help="Participants per written shard: the RESUME granularity, not a memory knob. A resume must "
        "use the value the run started with.",
    )
    _entry.add_workers_argument(p)
    p.add_argument("--overwrite", action="store_true", help="Rebuild even if the store exists.")
    p.add_argument(
        "--backfill-sessions", action="store_true",
        help="Write the store's sessions table (wearables/sessions.parquet: which visit row each deployment "
        "came from) into a store built before the table existed, from the segment index and the participants "
        "file; reads no signal. With --overwrite, replaces one. --dry-run checks it and writes nothing. The "
        "coverage read is priced against the default byte budget (this runner takes no budget flags; a local "
        "EmbracePlus store is far below it).",
    )
    p.add_argument("--reconcile-only", action="store_true", help="Print and write the reconciliation, then stop. Decodes nothing.")
    p.add_argument("--dry-run", action="store_true", help="Report what would be processed, then stop.")
    p.add_argument("--limit", type=int, default=None, help="Process at most this many participants (the first N in "
                   "sorted order). " + _entry.SUBSET_STORE_HELP)
    features = p.add_argument_group("derived tables (off by default)")
    features.add_argument("--with-features", action="store_true")
    features.add_argument(
        "--window-length", type=int, default=1,
        help="Rolling-window length in days. Defaults to 1 as on E4: a two-day deployment "
        "holds about one complete calendar day. EmbracePlus yields no circadian features "
        "(its deployments are too short); the descriptive ones still compute.",
    )
    features.add_argument("--window-step-size", type=int, default=1)
    features.add_argument(
        "--max-gap-days", type=int, default=None,
        help="REQUIRED with --with-features, no default. Blocks are deployment-defined here, "
        "so 0 is the natural value.",
    )
    features.add_argument("--min-valid-days-per-window", type=int, default=5)
    features.add_argument("--min-populated-profile-bins", type=int, default=classical.DEFAULT_MIN_POPULATED_PROFILE_BINS)
    features.add_argument(
        "--cosinor-transform", default=None, choices=list(cosinor.TRANSFORMS),
        help="REQUIRED with --with-features, no default. Input transform for cosinor only "
        "(never NPAR/descriptive): log_mg_plus_1 is GGIR's rule for enmo in g, log1p is for "
        "a count, raw leaves values unchanged. Refused before any work when --signal-column "
        "does not have the unit it assumes (cosinor.TRANSFORM_SIGNALS).",
    )

    return p


def get_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse ``argv`` into the runner's arguments."""
    # The backfill reads no signal, so it alone is parsed without the block floor;
    # every other mode, and the dashboard's reading of the parser, requires it.
    # Read by a parser of its own, so an abbreviation argparse accepts counts too.
    probe = argparse.ArgumentParser(add_help=False)
    probe.add_argument("--backfill-sessions", action="store_true")
    backfill = probe.parse_known_args(argv)[0].backfill_sessions
    parser = build_parser(backfill_sessions=backfill)
    args = parser.parse_args(argv)
    if backfill:
        # It reads no signal and writes only the sessions table: a flag choosing what to process or
        # what else to write would be ignored in silence, so it is refused.
        ignored = [flag for flag, given in (("--reconcile-only", args.reconcile_only),
                                            ("--participants", args.participants is not None),
                                            ("--limit", args.limit is not None),
                                            ("--with-features", args.with_features)) if given]
        if ignored:
            parser.error(f"--backfill-sessions writes the store's sessions table from the index and reads no "
                         f"signal; it takes no {', '.join(ignored)}")
    else:
        _entry.refuse_unbuildable(parser, args)
    if args.resample_hz == "off":
        args.resample_hz = None
    elif args.resample_hz != "nominal":
        args.resample_hz = float(args.resample_hz)
    return args


def main(argv: list[str] | None = None) -> int:
    """Console entry point: parse ``argv`` and run. Returns the exit code.

    A stop (SIGTERM) unwinds cleanly, and a dataset another run is writing is
    refused with exit code 4 (``riseup.run._entry``).
    """
    return _entry.run_main('eplus', run, get_args, argv)


if __name__ == "__main__":
    raise SystemExit(main())
