#!/usr/bin/env python
"""Process a folder of Empatica EmbracePlus recordings into the canonical tables.

Reads the segment index that python -m riseup.run.eplus_materialize wrote,
opens the files of every session it matched to a participant, and writes the
canonical tables (epochs, coverage, intervals, daily) and the sessions table
under wearables/. A stopped run resumes when the same command is run again,
without --overwrite.

examples:
  # Count the index's sessions in each state; read no signal.
  python -m riseup.run.eplus --data-root my-study --reconcile-only

  # Build the canonical tables (60 stands for your study's own value).
  python -m riseup.run.eplus --data-root my-study --min-block-s 60

  # Build them again, for two participants only.
  python -m riseup.run.eplus --data-root my-study --min-block-s 60 --participants sub-001 sub-002 --overwrite

  # Add the sessions table to tables built before it existed; read no signal.
  python -m riseup.run.eplus --data-root my-study --backfill-sessions
"""

# For developers (the docstring above is the command's --help description, shown as written):
#
# **This script stops at the canonical tables.** It produces the representation of
# the data and nothing downstream of it; the derived tables live behind
# ``--with-features`` for when you want them.
#
#     index -> fetch() -> adapt() -> accelerometer pipeline -> CONFORMANCE GATE
#         -> epochs @60s ------------> wearables/epochs/epoch_60s.parquet
#         -> epochs @3600s -----------> wearables/epochs/epoch_3600s.parquet
#         -> intervals (one row/night) -> wearables/intervals.parquet
#         -> daily (one row/day) ------> wearables/daily.parquet
#
# Deliberately the same shape as ``riseup.run.e4``, because it is the same
# pipeline over the same vendor's other device: the sensor routes are
# dataset-agnostic and everything EmbracePlus-specific lives behind
# ``dataset="eplus"`` in the adapter. Read the two side by side.
#
# Five things this script does that ``riseup.run.e4`` does differently
# ---------------------------------------------------------------------
#
# 1. **It never lists the root.** ``fetch()`` reads ``cache/deployments.parquet``
#    and ``cache/segments.parquet`` -- the index ``riseup.run.eplus_materialize``
#    built -- and the cohort is every deployment the index reconciled as
#    ``matched``. A STALE index (a different cut, a re-cast participants file, a
#    root whose file count changed) is refused unless ``--allow-stale-index``.
# 2. **The session is the deployment, not the visit code.** The canonical
#    ``session_id`` is ``<code>-<serial suffix>-<UTC start>``; the study's
#    ``session_id`` is the visit code and stays in the supplied file. The
#    deployment table is the bridge, and each deployment's visit rides on its
#    QC sidecar.
# 3. **Two value flags are required with no default.** ``--min-block-s`` drops
#    every stream block shorter than it (the device writes a few very short
#    blocks when it shuts down, at implausible rates); it decides which samples
#    exist, so every mode that reads signal requires it (``--reconcile-only`` and
#    ``--backfill-sessions`` read none). And ``--max-gap-days`` with
#    ``--with-features``, as on E4.
# 4. **It gates on the index's measured duration** (``--min-session-hours``, 6 h
#    by default: the sleep detector's own minimum day), so the gate costs no
#    decode.
# 5. **There is no timezone.** Each file carries a UTC offset and the adapter
#    builds the local axis from it; a deployment whose offset decreases between
#    files (a DST fall-back, or a westward flight) is refused and named on the
#    quality record. The DST criterion downstream cannot run, and the feature store's
#    ``config.json`` records the offsets seen rather than a zone.
#
# **A refusal is recorded; a crash holds the store.** The batch loop is
# ``io/batch_run.run_batches``, shared with the Axivity and E4 runners. A participant
# whose every deployment the adapter refuses is named in the output and in the
# reconciliation file, and the store still completes. A participant that *crashes*
# leaves its whole batch unwritten and the store pending: fix the cause and re-run
# without ``--overwrite`` to retry exactly those batches (if the fix installs or changes
# riseup, scikit-digital-health or NeuroKit2, whose versions the build records, the resume is
# refused: rebuild with ``--overwrite``).
#
# Also written, alongside the tables but not as one of them:
#
#     <data-root>/wearables/qc/<participant_id>_qc_summary.json
#         Per-*recording* QC, plus every deployment's adapter sidecar (blocks
#         dropped, offsets, the temperature hold, refusals).
#
#     <data-root>/wearables/qc/eplus_deployment_reconciliation.json
#         The index's reconciliation and this run's duration gate, both
#         directions, never netted.
#
# The sessions table
# ------------------
# One device per person at a time: a participant two of whose deployments
# overlap in time is refused by the adapter, before any of their signal is read
# (``eplus_fetch.fetch_subject``, ``datasets/eplus/sessions.refusals_for_overlaps``,
# ``ParticipantRefused`` naming the two), recorded with the run's other
# refusals, and left out of these run-wide checks; the run never chooses
# between them, and the study keeps one of the two visit rows in its
# participants file. A participant listed under a code whose two bands' serial
# numbers end alike, which the index cannot tell apart, is refused by the adapter
# (``eplus_fetch.fetch_subject``, ``ParticipantRefused``) before any of their
# signal is read, recorded with the run's other refusals, and left out of these
# run-wide checks; the others are built.
#
# The store's sessions are deployments and the participants file is keyed by
# visit, so the store also records which visit row each deployment came from:
# ``wearables/sessions.parquet`` (``schema.SESSIONS_COLUMNS``, an optional
# canonical table), written with
# the other tables in every batch (``datasets/eplus/sessions.session_rows``, read
# back from the index's join), every deployment the run will process mapped
# before any signal is read, so a participants file the index cannot map is
# refused in seconds. A store built before the table existed gets it from
# ``--backfill-sessions``, which reads the coverage table, the index and the
# participants file, and no signal (and so takes no ``--reconcile-only``,
# ``--participants``, ``--limit`` or ``--with-features``)::
#
#     python -m riseup.run.eplus --data-root <root> --backfill-sessions
#
# ``--data-root`` is required, as it is by every pathway runner: a default would
# name a folder of the repository, which an installed copy does not have.
#
# Before anything is read, ``get_args`` refuses as bad arguments (exit 2) a run
# that would open a file without fastavro (``materialize.reader_missing``), and
# ``run`` refuses (exit 1) ``--participants`` naming someone with no usable
# deployment, and tables built from a segment index that has since been rebuilt
# (the build record's ``index_built_at`` against the manifest's ``built_at``).


import argparse
import functools
import json
import os
import sys
import typing as t
import warnings
from pathlib import Path

import pandas as pd

from riseup.run import _entry
from riseup.preprocessing import extract_canonical_tables
from riseup.preprocessing.datasets import get_root_check
from riseup.preprocessing.datasets.eplus import adapt as eplus_adapt, compliance as eplus_compliance
from riseup.preprocessing.datasets.eplus import fetch as eplus_fetch
from riseup.preprocessing.datasets.eplus import materialize
from riseup.preprocessing.datasets.eplus import sessions as eplus_sessions
from riseup.preprocessing import build_cost
from riseup.preprocessing.io import batch_run, budget, canonical, paths, run_marker
from riseup.preprocessing.io import features as features_io
from riseup.preprocessing.io import qc_summary
from riseup.preprocessing import schema, timebase
from riseup.preprocessing.schema import (
    ALLOWED_EPOCH_LENGTHS_S,
    ALLOWED_RAW_ACC_EPOCH_LENGTHS_S,
)
from riseup.preprocessing.sensors import bvp as bvp_pipeline
from riseup.preprocessing.sensors import eda as eda_pipeline
from riseup.preprocessing.sensors.accelerometer import calibration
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
from riseup.preprocessing.tables.epochs import aggregate_seconds
from riseup.preprocessing.windowing import classical
from riseup.preprocessing.windowing.features.circadian import cosinor

#: Same choice as riseup.run.e4, for the same reason: no steps, no vendor HR on
#: this path, so ENMO feeds daily validity and the sweep.
DEFAULT_SIGNAL_COLUMN = "enmo"

#: `skdh.sleep.Sleep`'s own `min_day_hours`: below it a deployment yields no
#: nightly row and staging rejects its epochs (see riseup.run.e4 for the account).
#: Read off the index's measured `duration_h`, so the gate costs no decode.
DEFAULT_MIN_SESSION_HOURS = 6.0

#: The rates the device records skin conductance at (the adapter's declaration): a gap tolerance below one
#: interval at every one of them is refused when the command's options are read (``_entry.refuse_unbuildable``).
_EDA_RATES_HZ: tuple[float, ...] = eplus_adapt.ADMISSIBLE_RATES_HZ[eplus_adapt.STREAM_EDA]

#: Name of the reconciliation diagnostic inside the QC directory; defined with the
#: pathway (``datasets.eplus.fetch``) and re-exported here.
RECONCILIATION_NAME = eplus_fetch.RECONCILIATION_NAME

#: How a study leaves an EmbracePlus recording out: the participants file lists visits, and the
#: segment index is built against that file.
LEAVE_OUT_VISIT: str = (
    "leave its visit's row out of the participants file, then build the segment index again "
    f"({materialize.index_command(overwrite=True)}, with the settings its manifest records) and the canonical "
    "tables again with --overwrite"
)


# --- reconciliation ----------------------------------------------------------


def reconciliation_path(data_root: Path) -> Path:
    """Inside the store's ``qc/``: only interpretable next to the tables."""
    return canonical.qc_dir(data_root) / RECONCILIATION_NAME


def write_reconciliation(data_root: Path, report: dict) -> Path:
    path = reconciliation_path(data_root)
    # Renamed into place whole: a file torn by a kill or a full disk would be kept as the build's count.
    paths.write_bytes(path, (json.dumps(report, indent=2, default=str) + "\n").encode("utf-8"), None)
    return path


def format_reconciliation(report: dict) -> str:
    """The end-of-run summary. Every state named, nothing netted."""
    lines = [f"  sessions in the index           {report['n_deployments']:>5}"]
    for state, row in report["per_state"].items():
        lines.append(
            f"    {state:<17}            {row['n_deployments']:>5}  "
            f"{budget.human(row['n_bytes']):>10}  {row['hours']:>9.1f} h"
        )
    lines += [
        f"    matched but shorter than {report['min_session_hours']:g} h"
        f"{'':>3}{len(report['too_short']):>5}",
        f"  USABLE sessions                 {len(report['usable']):>5}"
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
    participants: pd.DataFrame,
    min_block_s: float,
    min_session_hours: float,
    source: str | None,
    epoch_length_s: int,
    metrics: tuple[str, ...],
    wear_method: str,
    day_window: tuple[int, int],
    resample_hz: float | str | None,
    calibration_min_hours: float,
    aggregate_to: int | None,
    min_wear_fraction_per_hour: float,
    min_valid_hours_per_day: int,
    sensors: tuple[str, ...],
    eda_kwargs: dict,
    bvp_kwargs: dict,
    skin_temperature_range_c: tuple[float, float],
) -> dict:
    """One participant, Avro to their share of every canonical table.

    The adapter refuses a participant the participants file lists under a code whose bands it cannot tell apart
    (``ParticipantRefused``, before anything is decoded), and the run records it.
    """
    return extract_canonical_tables(
        data_root,
        subject_id,
        participant_id=subject_id,
        dataset="eplus",
        min_wear_fraction_per_hour=min_wear_fraction_per_hour,
        min_valid_hours_per_day=min_valid_hours_per_day,
        aggregate_to=aggregate_to,
        source=source,
        fetch_kwargs={
            "min_block_s": min_block_s,
            "min_session_hours": min_session_hours,
            "deployments": deployments,
            "segments": segments,
            "participants": participants,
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
    scalar view a reader scanning a cohort's quality records wants first.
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
    """The EmbracePlus facts the shared quality record has no key for: every deployment's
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
        f"{adapter['n_deployments']} sessions adapted"
    ]
    lines += [f"refused {item['deployment_id']}: {item['reason']}" for item in adapter["refused"]]
    return lines


# --- orchestration -----------------------------------------------------------


#: The optional canonical tables this pathway writes (``canonical.OPTIONAL_TABLES``): ``eplus_sessions.OPTIONAL_TABLES``.
OPTIONAL_TABLES: tuple[str, ...] = eplus_sessions.OPTIONAL_TABLES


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
        print(f"error: {root} holds no epochs table: there are no tables to give a sessions table", file=sys.stderr)
        return 1
    unfinished = [f"epochs at {e} s ({state})" for e in lengths
                  if (state := canonical.canonical_table_state(root, "epochs", epoch_length_s=e)) != canonical.STATE_COMPLETE]
    sharded = [e for e in lengths if canonical.read_shard_index(root, "epochs", epoch_length_s=e) is not None]
    if unfinished or sharded:
        print("error: the canonical tables are not finished ("
              + ", ".join(unfinished + [f"epochs at {e} s still sharded" for e in sharded])
              + "): finish their build (python -m riseup.run.eplus --data-root <folder> --min-block-s ...), which writes "
              "the sessions table itself", file=sys.stderr)
        return 1
    state = sessions_table.sessions_state(root)
    if state == canonical.STATE_COMPLETE and not args.overwrite:
        print(f"\n{canonical.wearables_dir(root)} already holds a sessions table. Pass --overwrite to replace it.")
        return _entry.EXIT_ALREADY_COMPLETE
    if state in (canonical.STATE_PARTIAL, canonical.STATE_STALE):
        print(f"error: the sessions table is {state}: a build is writing it", file=sys.stderr)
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
        print("REFUSED: the sessions table would not describe these tables:\n  - " + "\n  - ".join(problems),
              file=sys.stderr)
        return 1
    if args.dry_run:
        print(f"\n  would write {len(rows):,} session(s) of "
              f"{int(rows['participant_id'].nunique()):,} participant(s) to "
              f"{canonical.canonical_path(root, 'sessions')}. Nothing was written.")
        return 0
    with run_marker.hold(root, command=_entry.command_line("eplus"), writes=run_marker.parts(tables=True)):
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
    subject = process_subject(data_root, participant, participants=participants, **settings)
    subject["sessions"] = eplus_sessions.session_rows(settings["deployments"], participants, subject["epochs"])
    return subject


def run(args: argparse.Namespace) -> int:
    """Drive the whole run. Returns a process exit code."""
    if args.batch_size < 1:
        print(f"error: --batch-size: must be 1 or more, not {args.batch_size}", file=sys.stderr)
        return 2
    if args.min_block_s is not None and args.min_block_s <= 0:
        print(f"error: --min-block-s: must be above 0, not {args.min_block_s:g}", file=sys.stderr)
        return 2
    if args.with_features and args.max_gap_days is None:
        print(
            "error: --with-features: needs --max-gap-days, the longest run of missing days a window may bridge, "
            "which depends on the cohort and has no default. An EmbracePlus session is one block of "
            "coverage, so 0 is the natural value for this cohort.",
            file=sys.stderr,
        )
        return 2
    # The cosinor transform decides what the circadian values mean, so it is
    # stated rather than defaulted. It, and every other sweep setting that would
    # fail every participant (a window length or step out of range, a QC
    # threshold below its floor), is refused here -- before any work -- by the
    # sweep's own check, rather than by every participant's sweep in turn. The
    # timezone is each recording's own, checked when the recording is read.
    if args.with_features:
        if args.cosinor_transform is None:
            print(
                "error: --with-features: needs --cosinor-transform: log_mg_plus_1 for enmo, "
                "log1p for a count, or raw. It has no default, since it decides what the circadian "
                "values mean.",
                file=sys.stderr,
            )
            return 2
        try:
            classical.check_sweep_settings(
                length=args.window_length, step_size=args.window_step_size, signal_column=args.signal_column,
                max_gap_days=args.max_gap_days, min_valid_days_per_window=args.min_valid_days_per_window,
                min_populated_profile_bins=args.min_populated_profile_bins, timezone=None,
                cosinor_transform=args.cosinor_transform, **ACCELEROMETER_SWEEP_RULES,
            )
        except ValueError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
    root = Path(args.data_root)
    missing = _entry.refuse_missing_folder(root)
    if missing is not None:
        return missing

    # The input gate before anything is read: every reason this root does not
    # fit the pathway, named at once, rather than one per crash.
    compliance = get_root_check("eplus")(root, source=args.source)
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
            "\nREFUSED: the segment index is stale: build it again with "
            f"{materialize.index_command(materialize.read_manifest(root), overwrite=True)} (the settings it was "
            "built with), or pass --allow-stale-index to process what the index describes anyway.",
            file=sys.stderr,
        )
        return 1

    if args.backfill_sessions:
        return backfill_sessions(root, deployments, args)

    report = eplus_fetch.deployment_report(
        root, min_session_hours=args.min_session_hours, deployments=deployments
    )
    print(f"\nSession reconciliation at {root}:")
    print(format_reconciliation(report))
    report["index_status"] = status.value
    # The block floor this file records is the one the tables were made with (the dashboard reads it so). A
    # --reconcile-only run reads no block and records the --min-block-s given, else none; it writes the file only
    # into a folder that holds no tables; into one that does, as their build would have made it, at its own settings
    # (batch_run.reconciliation_action).
    report["min_block_s"] = None if args.min_block_s is None else float(args.min_block_s)

    if args.reconcile_only:
        # Under the folder's run marker, as every write: a build may be running, and is then refused. Into a folder
        # that holds tables, the file is written only as their build would have made it (reconciliation_action).
        with run_marker.hold(root, command=_entry.command_line("eplus")):
            path = reconciliation_path(root)
            action, recorded = batch_run.reconciliation_action(root, path)
            if action == batch_run.RECONCILE_KEEP:
                print("\n" + batch_run.kept_reconciliation(root, path))
            elif action == batch_run.RECONCILE_NONE:
                print("\n" + batch_run.unremade_reconciliation(path))
            elif action == batch_run.RECONCILE_REMAKE:
                if recorded["min_session_hours"] != args.min_session_hours:
                    report = {**eplus_fetch.deployment_report(root, min_session_hours=recorded["min_session_hours"],
                                                              deployments=deployments),
                              "index_status": status.value}
                    print(f"\nAt the build's --min-session-hours ({recorded['min_session_hours']:g} h):")
                    print(format_reconciliation(report))
                report["min_block_s"] = None if recorded["min_block_s"] is None else float(recorded["min_block_s"])
                report[canonical.PARTICIPANTS_REFUSED] = recorded[canonical.PARTICIPANTS_REFUSED]
                finished, replaced = canonical.read_build_record(root).get("complete") is True, path.exists()
                print("\n" + batch_run.remade_reconciliation(write_reconciliation(root, report), recorded,
                                                             finished=finished, replaced=replaced))
            else:
                print(f"\n  wrote {write_reconciliation(root, report)}\n  Nothing else was read or written.")
        return 0

    participants = participants_table.read_participants(root)
    if args.participants:
        # Each participant named must have a session to process; one without is named and refused here, before
        # anything is read, never met later as an empty plan.
        unusable = _unusable_participants(args.participants, report, deployments, participants)
        if unusable:
            print(
                f"\nREFUSED: --participants names {len(unusable)} participant(s) with no usable session, so there "
                "is nothing to process for them:\n  - " + "\n  - ".join(f"{who}: {why}" for who, why in unusable)
                + f"\nA usable session is one the segment index matched to the participant and at least "
                f"--min-session-hours ({args.min_session_hours:g} h) long; --reconcile-only counts them. Name "
                "participants by their participant_id, or leave --participants out to process everyone with one.",
                file=sys.stderr,
            )
            return 1
    subjects = args.participants or report["participants_usable"]
    if not subjects:
        print(f"\nNo usable participant in {root}. Nothing to do.")
        return 1
    if args.limit is not None:
        subjects = subjects[: args.limit]

    aggregate_to = aggregate_seconds(args.aggregate_to)
    resolutions = batch_run.epoch_resolutions(args.epoch_length_s, aggregate_to)

    build_settings = _entry.build_settings('eplus', args, constants={
        **calibration.BUILD_SETTINGS, **_entry.device_settings(eplus_compliance.PATHWAY, eplus_adapt.TEMPERATURE_KIND)}, **_index_settings(root))
    if canonical.store_is_written(root, resolutions, OPTIONAL_TABLES) and not args.overwrite:
        rebuilt = _index_rebuilt_since_tables(root)
        if rebuilt is not None:
            # Tables made from another index than the one now on disk are out of date, not complete: refused
            # (exit 1, never 3), as a stale index is.
            print(f"\nREFUSED: {rebuilt}. Build the tables again with --overwrite.", file=sys.stderr)
            return 1
        print(
            f"\n{canonical.table_dir(root, 'epochs')} already holds a "
            f"{args.epoch_length_s}s epoch table. "
            + _entry.already_complete_words(root, subjects, recorded="participants", unrecorded=["--limit"])
        )
        if not args.dry_run:
            _entry.close_written_build(root, resolutions, command=_entry.command_line('eplus'),
                                       settings=build_settings, optional_tables=OPTIONAL_TABLES,
                                       rates=batch_run.recorded_rates)
        return _entry.EXIT_ALREADY_COMPLETE

    if (args.participants or args.limit is not None) and args.overwrite:
        warnings.warn(
            f"the canonical tables will be REPLACED by these {len(subjects)} participant(s) alone. They hold "
            "the whole dataset folder: run again without --participants and --limit to build them for everyone.",
            UserWarning,
            stacklevel=1,
        )

    usable = eplus_fetch.usable_deployments(
        root, min_session_hours=args.min_session_hours, deployments=deployments
    )
    # A participant listed under a code whose bands cannot be told apart is refused by the adapter, before any of
    # their signal is read, and recorded with the run's other refusals; the run-wide checks below leave them out.
    serial_refused = {who: why for who, why in
                      eplus_sessions.refusals_for_serial_clashes(participants, deployments).items()
                      if who in set(subjects)}
    chosen = usable[usable["participant_id"].astype(str).isin(set(subjects) - set(serial_refused))]
    # One device per person at a time: a participant two of whose recordings overlap in time is refused by the
    # adapter, before any of their signal is read, naming the two, and recorded with the run's other refusals; the run
    # never chooses between them, and the run-wide check below leaves them out.
    processed = chosen[["participant_id", "deployment_id"]].rename(columns={"deployment_id": schema.SESSION_COLUMN})
    overlap_refused = eplus_sessions.overlapping_sessions(deployments, processed)
    chosen = chosen[~chosen["participant_id"].astype(str).isin(set(overlap_refused))]
    # Before any signal is read, every deployment this run will process is mapped to the visit row it came from, read
    # back from the index's join (the store's sessions table), so a participants file the index cannot map (two rows
    # of one participant, code and day) is refused now, not after a participant's processing. Each participant's own
    # rows are mapped again from its epochs, below, since a refused deployment writes none.
    processed = chosen[["participant_id", "deployment_id"]].rename(columns={"deployment_id": schema.SESSION_COLUMN})
    try:
        eplus_sessions.session_rows(deployments, participants, processed)
    except ValueError as exc:
        print(f"REFUSED: the sessions table cannot be written: {exc}", file=sys.stderr)
        return 1

    if args.dry_run:
        built = [who for who in subjects if who not in serial_refused and who not in overlap_refused]
        print(f"\n  would process {len(built)} participant(s), {len(chosen)} session(s):")
        print(f"    {', '.join(built)}")
        if serial_refused:
            print(f"  would refuse {len(serial_refused)} participant(s) listed under a code whose bands cannot be told "
                  f"apart (the folder check names the bands): {', '.join(serial_refused)}")
        if overlap_refused:
            print(f"  would refuse {len(overlap_refused)} participant(s) two of whose sessions overlap in time:")
            print("\n".join(f"    {who}: {named}" for who, named in overlap_refused.items()))
        print(
            f"  would decode {budget.human(int(chosen['n_bytes'].sum()))} of Avro "
            f"({chosen['duration_h'].sum():.0f} h of signal)"
        )
        print(f"  would write to {canonical.wearables_dir(root)}")
        print("  Nothing was read or written.")
        return 0

    sensors = tuple(args.sensors)
    eda_kwargs = _entry.eda_settings(args)
    bvp_kwargs = _entry.bvp_settings(args)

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
        build_settings=build_settings,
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
        subset_options=("--participants", "--limit"),
    )
    batch_run.print_result(result, root)
    _entry.report_batches(result)
    # A refusal is a decision about a participant the reconciliation counted as
    # usable, so it is recorded beside that count: the build's, in all its runs.
    report[canonical.PARTICIPANTS_REFUSED] = batch_run.build_refusals(root, result)
    print(f"  reconciliation   -> {write_reconciliation(root, report)}")
    batch_run.report_participants_file(root)
    batch_run.report_clipped_recordings(result, root, leave_out=LEAVE_OUT_VISIT)
    return result.exit_code


def _index_settings(root: Path) -> dict:
    """The segment index's own settings, which decide the deployments a build reads: for its record.

    ``index_built_at`` (the manifest's ``built_at``) says which index the tables were made from, so tables built
    from an index since rebuilt are refused rather than counted complete (:func:`_index_rebuilt_since_tables`), and a
    resume over a rebuilt index is refused by the build's fingerprint.
    """
    manifest = materialize.read_manifest(root) or {}
    return {"index_gap_hours": manifest.get("gap_hours"),
            "index_join_tolerance_days": manifest.get("join_tolerance_days"),
            "index_built_at": manifest.get("built_at")}


def _index_rebuilt_since_tables(root: Path) -> str | None:
    """Why the folder's tables were made from another segment index than the one now on disk, or ``None``.

    Read from the tables' build record (``index_built_at``) and the index's manifest (``materialize.rebuilt_since``).
    """
    built_from = ((canonical.read_build_record(root) or {}).get("settings") or {}).get("index_built_at")
    return materialize.rebuilt_since(built_from, root)


def _unusable_participants(named: t.Sequence[str], report: dict, deployments: pd.DataFrame,
                           participants: pd.DataFrame) -> list[tuple[str, str]]:
    """Each participant of ``named`` with no usable deployment, with why, in the order named.

    ``report`` is :func:`eplus_fetch.deployment_report`'s (its ``participants_usable``); ``deployments`` the
    index's; ``participants`` the participants file.
    """
    usable = set(report["participants_usable"])
    matched = set(deployments.loc[(deployments["reconciliation"] == materialize.MATCHED).to_numpy(dtype=bool),
                                  "participant_id"].dropna().astype(str))
    listed = set(participants[schema.PARTICIPANT_ID_COLUMN].astype(str))
    out = []
    for who in dict.fromkeys(str(p) for p in named):
        if who in usable:
            continue
        if who in matched:
            why = f"every session matched to them is shorter than --min-session-hours ({report['min_session_hours']:g} h)"
        elif who in listed:
            why = "no session in the segment index is matched to them"
        else:
            why = "not in the participants file"
        out.append((who, why))
    return out


#: What ``--help`` ends with: usage examples, printed line for line (``_entry.ExamplesHelpFormatter``).


def build_parser(*, backfill_sessions: bool = False, reconcile_only: bool = False) -> argparse.ArgumentParser:
    """The runner's command line, one definition: the dashboard composes from it too.

    ``backfill_sessions`` and ``reconcile_only`` build it for ``--backfill-sessions``
    and ``--reconcile-only``, which read no signal and so need no
    ``--min-block-s``; every other mode requires it.
    """
    p = argparse.ArgumentParser(description=_entry.help_description(__doc__, "eplus"),
                                formatter_class=_entry.CommandHelpFormatter)
    p.add_argument("--data-root", type=_entry.dataset_root_path, required=True, metavar="FOLDER",
                   help="The dataset folder (required): the one python -m riseup.run.eplus_materialize indexed.")
    p.add_argument(
        "--min-block-s", type=float, required=not (backfill_sessions or reconcile_only), metavar="S",
        help="Drop every block of signal shorter than S seconds (its samples divided by its rate), and count it. "
        "The device writes a few very short blocks when it shuts down, at rates that cannot be trusted. Above 0, "
        "with no default: it decides which samples the tables are made from, so it is your study's choice "
        "(cache/segments.parquet gives every block's length). Required by every run that reads signal: "
        "--reconcile-only reads none and does without it, and --backfill-sessions refuses it.",
    )
    p.add_argument(
        "--participants", nargs="*", default=None, metavar="ID",
        help="Process only these participants, by their participant_id in the participants file (not a code or "
        "a session's name), such as sub-001 sub-002; by default every participant with a usable session. One "
        "with no usable session is refused by name. " + _entry.SUBSET_STORE_HELP,
    )
    p.add_argument(
        "--source", default=None, metavar="TEXT",
        help="The source written on every row; by default the study's Acronym and the device model the files "
        "record, <Acronym>_<model>, such as mystudy_EMBRACEPLUS.",
    )
    p.add_argument(
        "--min-session-hours", type=float, default=DEFAULT_MIN_SESSION_HOURS, metavar="H",
        help="Leave out sessions shorter than H hours, measured in the segment index from first sample to last, "
        "so the check reads no signal. The default is the shortest day the sleep detector (scikit-digital-health) "
        "analyses: a shorter session would be kept with no sleep detected. 0 keeps every session; below 0 is refused.",
    )
    p.add_argument(
        "--allow-stale-index", action="store_true",
        help="Run even though the segment index is stale (built with other settings, against another "
        "participants file, or from a folder whose number of files has changed), on the sessions it describes.",
    )
    # One default on every device (calibration.DEFAULT_MIN_HOURS); a shorter session of at least 12 hours is fitted on
    # all its data.
    p.add_argument(
        "--calibration-min-hours", type=float, default=calibration.DEFAULT_MIN_HOURS, metavar="H",
        help="The hours of data the accelerometer's calibration fits first, from the start of each session, rounded "
        "up to a whole multiple of 12, with 12 the least. The default is the method's (van Hees et al. 2014) and "
        "scikit-digital-health's. A session holding less than this, but at least 12 hours, is fitted on all its "
        "data; a session holding less than 12 hours is used as recorded. Whether each session was calibrated is in "
        "the quality record.",
    )
    p.add_argument(
        "--epoch-length-s", type=int, default=60, choices=list(ALLOWED_RAW_ACC_EPOCH_LENGTHS_S), metavar="S",
        help=f"The epoch length, in seconds: one of {', '.join(map(str, ALLOWED_RAW_ACC_EPOCH_LENGTHS_S))}.",
    )
    p.add_argument(
        "--aggregate-to", default="3600",
        choices=[*[str(v) for v in ALLOWED_EPOCH_LENGTHS_S], NO_AGGREGATE], metavar="S",
        help="Also write the epochs averaged to S seconds (one of "
        f"{', '.join(map(str, ALLOWED_EPOCH_LENGTHS_S))}, and longer than --epoch-length-s): enmo, hr_avg and "
        "eda_scl_mean are averaged over worn minutes only; temp_avg, eda_valid_fraction and bvp_quality_mean over "
        "every minute; n_valid_minutes counts the worn minutes and wear_flag is worked out again from them at "
        f"--min-wear-fraction-per-hour. '{NO_AGGREGATE}' writes no such table.",
    )
    p.add_argument("--metrics", nargs="+", default=["enmo", "mad"], choices=["enmo", "mad"], metavar="NAME",
                   help="The movement measures computed for each epoch: enmo, mad, or both.")
    eda_bvp = p.add_argument_group(
        "skin conductance and pulse",
        "The other two signals. Each is processed at its own rate and summarised onto\n"
        "the accelerometer's epochs. The same options as python -m riseup.run.e4.",
    )
    eda_bvp.add_argument(
        "--sensors", nargs="+", default=["accelerometer", "eda", "bvp"],
        choices=["accelerometer", "eda", "bvp"], metavar="NAME",
        help="The sensors to process, and so the signals read: accelerometer (with temperature), eda (skin "
             "conductance, with temperature) and bvp (the pulse wave). accelerometer is required: it sets the "
             "epochs, wear and sleep. eda and bvp need NeuroKit2, which the e4 extra installs (riseup[e4]).",
    )
    eda_bvp.add_argument(
        "--scr-amplitude-min-us", type=float, default=eda_pipeline.decompose.DEFAULT_SCR_AMPLITUDE_MIN_US,
        metavar="X", help="The smallest skin-conductance response counted, in microsiemens.")
    eda_bvp.add_argument(
        "--min-eda-coverage", type=float, default=eda_pipeline.epoching.DEFAULT_MIN_EDA_COVERAGE, metavar="F",
        help="The share of an epoch's skin-conductance samples that must be valid for eda_scl_mean to be "
        "reported.")
    eda_bvp.add_argument(
        "--eda-range-us", nargs=2, type=float, default=list(eda_pipeline.quality.DEFAULT_EDA_RANGE_US),
        metavar=("LOW", "HIGH"),
        help="Plausible skin conductance, in microsiemens (Kleckner et al. 2018, rule 1).")
    eda_bvp.add_argument(
        "--eda-max-slew", type=float, default=eda_pipeline.quality.DEFAULT_MAX_SLEW_US_PER_S, metavar="X",
        help="The largest plausible change in skin conductance, in microsiemens per second (rule 2).")
    eda_bvp.add_argument(
        "--eda-temperature-range-c", nargs=2, type=float,
        default=list(eda_pipeline.quality.DEFAULT_TEMPERATURE_RANGE_C), metavar=("LOW", "HIGH"),
        help="Skin temperature that shows the band is worn, in degrees Celsius (rule 3). The quality record "
        "also compares the accelerometer's wear with this range; wear_flag is not changed by it.",
    )
    eda_bvp.add_argument(
        "--eda-dilation-s", type=float, default=eda_pipeline.quality.DEFAULT_DILATION_S, metavar="S",
        help="Seconds either side of an invalid stretch of skin conductance also treated as invalid (rule 4).")
    eda_bvp.add_argument(
        "--min-eda-segment-s", type=float, default=eda_pipeline.decompose.DEFAULT_MIN_SEGMENT_S, metavar="S",
        help="The shortest valid stretch of skin conductance analysed for responses, in seconds. A stretch must "
        f"hold at least {eda_pipeline.decompose.PHASIC_HIGHPASS_MIN_SAMPLES} samples, the fewest the filter that finds "
        "responses can process: below that at the slowest rate the device records skin conductance at "
        f"({min(_EDA_RATES_HZ):g} Hz, so {(eda_pipeline.decompose.PHASIC_HIGHPASS_MIN_SAMPLES - 1) / min(_EDA_RATES_HZ):g} s "
        "or less) is refused before anything runs.")
    eda_bvp.add_argument(
        "--eda-max-gap-s", type=float, default=eda_pipeline.decompose.DEFAULT_MAX_GAP_S, metavar="S",
        help="The longest gap between skin-conductance samples still treated as continuous; by default 1.5 "
        "sampling intervals. A wider gap is a hole in the recording, and a valid stretch is cut there, so that "
        "the filter that finds responses never runs across it. A session is stitched from many blocks, so "
        "this matters here. 0 or below, or below one sampling interval at the slowest rate the device records "
        f"skin conductance at ({min(_EDA_RATES_HZ):g} Hz, so below {1 / min(_EDA_RATES_HZ):g} s), is refused before "
        "anything runs, since a participant recorded at that rate would fail. A gap counts as a hole only when it "
        f"is more than {timebase.GAP_TOLERANCE_MARGIN * 100:g} %% longer than the value, which holds a band whose "
        f"clock runs a little slow; a recording whose clock runs more than {timebase.GAP_TOLERANCE_MARGIN * 100:g} %% "
        "slow needs a value longer than one interval.",
    )
    eda_bvp.add_argument(
        "--hr-range-bpm", nargs=2, type=float, default=list(bvp_pipeline.beats.DEFAULT_HR_RANGE_BPM),
        metavar=("LOW", "HIGH"),
        help="Plausible pulse rate, in beats per minute, for hr_avg and night-time pulse-rate variability alike: "
        "a beat interval implying a rate outside it is left out of hr_avg and becomes a gap in the variability's "
        "beats. The quality record states it.",
    )
    eda_bvp.add_argument(
        "--no-bvp-quality", action="store_true",
        help="Skip the pulse-quality check. While --prv-min-window-quality is above 0 it also leaves pulse-rate "
        "variability empty, since no window's quality is known.",
    )
    eda_bvp.add_argument(
        "--prv-window-length-s", type=int, default=bvp_pipeline.prv.DEFAULT_WINDOW_LENGTH_S, metavar="S",
        help="The window over which night-time pulse-rate variability is computed, in seconds.")
    eda_bvp.add_argument(
        "--prv-min-window-quality", type=float, default=bvp_pipeline.prv.DEFAULT_MIN_WINDOW_QUALITY,
        metavar="F",
        help="The mean pulse quality a window needs for its variability to be kept; 0 switches this rule off. "
        "Below 0 or above 1 is refused before anything runs.")
    eda_bvp.add_argument("--no-prv", action="store_true", help="Skip night-time pulse-rate variability.")
    p.add_argument(
        "--wear-method", default="accel_threshold", choices=["accel_threshold", "detach"], metavar="NAME",
        help="How non-wear is detected: accel_threshold (van Hees, from movement alone, as in GGIR; it suits any "
        "device) or detach (Vert et al. 2022, from movement and skin temperature, which this device records; its "
        "26 and 30 degree thresholds were set on another device, the GENEActiv). Under detach a session without "
        "temperature is set aside, named in a warning and in the quality record; the participant's other "
        "sessions are processed.",
    )
    p.add_argument(
        "--resample-hz", default="nominal", metavar="HZ",
        help="The sampling grid the accelerometer is aligned to before calibration: 'nominal', each session's "
        "own rate (the median of its blocks' rates, read as the nearest of the device's settings); a number, in "
        "Hz, above 0; or 'off'. Aligning resolves the few samples by which consecutive blocks overlap.",
    )
    p.add_argument(
        "--day-window-base", type=int, default=12, metavar="HOUR",
        help="The hour of day (0 to 23) at which each 24-hour search for sleep starts.",
    )
    p.add_argument(
        "--day-window-period", type=int, default=24, metavar="HOURS",
        help="The length of each search for sleep, in hours. Must be 24.",
    )
    p.add_argument("--signal-column", default=DEFAULT_SIGNAL_COLUMN, metavar="NAME",
                   help="The epoch column --with-features sweeps.")
    p.add_argument(
        "--min-wear-fraction-per-hour", type=float, default=DEFAULT_MIN_WEAR_FRACTION_PER_HOUR, metavar="F",
        help="The share of an hour that must be worn for the hour to count as worn in daily's n_valid_hours, "
        "and for an epoch of the --aggregate-to table to count as worn.",
    )
    p.add_argument(
        "--min-valid-hours-per-day", type=_entry.min_valid_hours_per_day,
        default=DEFAULT_MIN_VALID_HOURS_PER_DAY, metavar="H",
        help="Hours of wear (worn epochs times the epoch length) a day needs for daily's is_valid_day; GGIR's "
        "usual 16. A whole number from 1 to 24: daily keeps a row with no wear for each day between two "
        "sessions, which would count as valid at 0.",
    )
    p.add_argument(
        "--batch-size", type=int, default=5, metavar="N",
        help="Participants written together: a stopped run loses at most one batch, so this is how a run "
        "resumes, not how much memory it uses. A resumed run must use the value the run started with.",
    )
    _entry.add_workers_argument(p)
    p.add_argument("--overwrite", action="store_true",
                   help="Build the tables again, even though the folder already holds them.")
    p.add_argument(
        "--backfill-sessions", action="store_true",
        help="Write only the sessions table (wearables/sessions.parquet: which visit of the participants file "
        "each session was matched to) into finished tables built before it existed, from the segment index and "
        "the participants file; no signal is read. With --overwrite it replaces the table; with --dry-run it "
        "checks it and writes nothing. It refuses --min-block-s, --reconcile-only, --participants, --limit and "
        "--with-features, which it would ignore.",
    )
    p.add_argument(
        "--reconcile-only", action="store_true",
        help="Count the sessions in each state, write the count to wearables/qc/, then stop. No signal is read, "
        "so --min-block-s is not needed. Into a folder that already holds tables, the file is their build's: a "
        "finished build's is left as it is; for a build that has not finished, or that left no file, it is written "
        "as the build would write it, at its own settings and with the participants it refused. Refused while "
        "another run is writing the folder.",
    )
    p.add_argument(
        "--dry-run", action="store_true",
        help="Say who would be processed and how much would be read, then stop. On tables that already exist it "
        "stops earlier, with exit code 3, unless --overwrite is given.",
    )
    p.add_argument(
        "--limit", type=int, default=None, metavar="N",
        help="Process only the first N participants, in sorted order: for a quick trial, not a sample. "
        + _entry.SUBSET_STORE_HELP,
    )
    features = p.add_argument_group("windowed features (off by default)")
    features.add_argument("--with-features", action="store_true",
                          help="Also compute windowed features into features/.")
    features.add_argument(
        "--window-length", type=int, default=1, metavar="DAYS",
        help="The window length, in days. Measures of the daily rhythm need at least --min-valid-days-per-window "
        "valid days in a window, so a shorter window gets the descriptive features only.",
    )
    features.add_argument("--window-step-size", type=int, default=1, metavar="DAYS",
                          help="The step between windows, in days.")
    features.add_argument(
        "--max-gap-days", type=int, default=None, metavar="N",
        help="The longest run of missing days a window may span. Required with --with-features, with no "
        "default: it decides which windows exist. 0 lets no window span a missing day.",
    )
    features.add_argument(
        "--min-valid-days-per-window", type=int, default=5, metavar="N",
        help="Valid days a window needs for its measures of the daily rhythm; never fewer than 5.")
    features.add_argument(
        "--min-populated-profile-bins", type=int, default=classical.DEFAULT_MIN_POPULATED_PROFILE_BINS,
        metavar="N", help="Hours of the day (of 24) a window's average daily profile must cover.")
    features.add_argument(
        "--cosinor-transform", default=None, choices=list(cosinor.TRANSFORMS), metavar="NAME",
        help="How the signal is transformed before the cosinor fit, and only for it: log_mg_plus_1 (GGIR's "
        "rule for enmo in g), log1p (for a count) or raw. Required with --with-features, with no default: it "
        "decides what the rhythm's values mean. Refused before any work when --signal-column does not have the "
        "unit it assumes.",
    )

    return p


def get_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse ``argv`` into the runner's arguments.

    ``--backfill-sessions`` and ``--reconcile-only`` read no signal, so they alone
    are parsed without the block floor; every other mode, and the dashboard's
    reading of the parser, requires it. A run that would read a file needs
    fastavro (the ``eplus`` extra): without it the run is refused here, as bad
    arguments (exit 2), before the folder is checked or anything cleared, as a
    missing NeuroKit2 is (``_entry.refuse_unbuildable``).
    """
    # Read by a parser of its own, so an abbreviation argparse accepts counts too.
    probe = argparse.ArgumentParser(add_help=False)
    probe.add_argument("--backfill-sessions", action="store_true")
    probe.add_argument("--reconcile-only", action="store_true")
    known = probe.parse_known_args(argv)[0]
    backfill = known.backfill_sessions
    parser = build_parser(backfill_sessions=backfill, reconcile_only=known.reconcile_only)
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        parser.error(f"--limit: must be a whole number of participants, 1 or more, not {args.limit}")
    if backfill:
        # It reads no signal and writes only the sessions table: a flag choosing what to process or
        # what else to write would be ignored in silence, so it is refused.
        ignored = [flag for flag, given in (("--min-block-s", args.min_block_s is not None),
                                            ("--reconcile-only", args.reconcile_only),
                                            ("--participants", args.participants is not None),
                                            ("--limit", args.limit is not None),
                                            ("--with-features", args.with_features)) if given]
        if ignored:
            parser.error(f"--backfill-sessions writes the sessions table from the segment index and reads no "
                         f"signal; it takes no {', '.join(ignored)}")
    else:
        if not args.reconcile_only and (why := materialize.reader_missing()) is not None:
            parser.error(why)
        # The device records skin conductance at one of a few rates, so a gap tolerance or a shortest stretch that
        # the slowest of them cannot use is refused here, before a participant recorded at it fails.
        _entry.refuse_unbuildable(parser, args, eda_rates_hz=_EDA_RATES_HZ)
    _entry.resolve_resample_hz(parser, args)
    return args


def build(data_root: str | os.PathLike[str], **options: t.Any) -> dict[str, t.Any]:
    """Process a folder of Empatica EmbracePlus recordings into the canonical tables, from Python.

    This is the command ``python -m riseup.run.eplus`` run from Python, for
    a notebook or a script that should not have to open a terminal to
    process a study. It is the second of the two steps for this device:
    ``riseup.run.eplus_materialize.build`` first indexes the recordings,
    once, and this function reads that index to know which files to process
    for whom.

    It does what the command does, in the same order. It checks that the
    dataset folder is laid out as the EmbracePlus adapter expects (the
    *adapter* is the code that knows the device's files), and that the index
    is there and up to date. It takes each *session* that the index matched
    to a participant: a session is one unbroken stretch of recording, as
    the index cut it. It then turns each participant's raw signals into one
    row per minute (an *epoch*), detects non-wear and sleep, and writes the
    canonical tables (``epochs``, ``coverage``, ``intervals`` and
    ``daily``) under the folder's ``wearables/`` directory, with a
    ``sessions`` table that says which row of the participants file each
    session came from, and a record of the settings that built them.
    Everything the command prints is printed as it runs, and the call
    returns a summary of the run.

    In a terminal, a command says how it ended with an *exit code*, a small
    number that is 0 when all went well. From Python, the summary holds
    that number when the run finished (0, or 3 when there was nothing to
    build), and a run that did not finish raises
    ``riseup.run.CommandError``, which holds it too.

    The command and this function check the same things and write the same
    files, so use whichever suits where you work. To read the tables
    afterwards, use ``riseup.preprocessing.read_canonical_tables``.

    Parameters
    ----------
    data_root : str or pathlib.Path
        The dataset folder: the one that holds ``dataset_description.json``,
        the participants file, the EmbracePlus files under ``sourcedata/``,
        and the index under ``cache/``. It is the command's ``--data-root``.
    **options
        The command's options, as keyword arguments. Each has the name it
        has on the command line, without the leading dashes and with the
        other dashes as underscores, and the command's default:
        ``--min-block-s 60`` is ``min_block_s=60``. How a value is given
        depends on the option:

        - an option that takes one value takes a number or a string
          (``workers=4``, ``wear_method="detach"``);
        - an option that takes several values takes a list, a tuple or any
          other collection of them, or one string for a single value
          (``sensors=["accelerometer"]``);
        - an option that is on or off takes ``True`` or ``False``
          (``--overwrite`` is ``overwrite=True``);
        - ``None`` means "not given", and is accepted only for an option
          that has no default value (``participants=None``).

        The options given most often are described below. The command's
        reference page describes all of them, each with its default, and
        ``python -m riseup.run.eplus --help`` lists them.

    Other Parameters
    ----------------
    min_block_s : float
        Required by every call that reads the recordings. The device writes
        each signal in blocks (a start, a rate and the samples), and a few
        very short ones when it shuts down, at rates that cannot be
        trusted. A block shorter than this many seconds is left out, and
        counted. It has no default because it decides which samples the
        tables are made from: the index gives every block's length, which
        shows what a value would leave out. It must be above 0. Two calls
        read no recording and do without it: ``reconcile_only=True``,
        which only counts the sessions in each state, and
        ``backfill_sessions=True``, which only adds the ``sessions`` table
        to tables built before that table existed, and refuses it.
    sensors : list of str, default ["accelerometer", "eda", "bvp"]
        The sensors to process: movement (``"accelerometer"``), skin
        conductance (``"eda"``) and pulse (``"bvp"``); all three by
        default. ``"accelerometer"`` is required, because it sets the
        epochs, wear and sleep. The other two need the NeuroKit2 library,
        which the ``e4`` extra installs (``pip install "riseup[e4]"``). The
        columns of a sensor left out stay in the tables, with every value
        missing, never zero.
    participants : list of str, optional
        Process only these participants, named by their ``participant_id``
        in the participants file. By default, every participant with a
        usable session: one the index matched to them, and at least 6 hours
        long (``min_session_hours`` changes that). A participant named here
        who has no usable session is refused by name, before any recording
        is read.
    overwrite : bool, default False
        ``True`` builds the tables again when the folder already holds
        them; by default they are left as they are, and the call returns
        exit code 3. With ``participants``, the tables are replaced by
        those participants' alone, and a warning says so.
    workers : int, default 1
        How many participants are processed at once, each in a process of
        its own; one at a time by default. More is faster and uses more
        memory; the tables are the same. In a script, see Notes.

    Returns
    -------
    dict
        A summary of the run, with these keys:

        - ``exit_code``: 0 when the run finished, and 3 when the folder
          already held the tables, so that nothing was built
          (``overwrite=True`` builds them again);
        - ``command``: the same run as a command line, to keep with your
          results or to run in a terminal;
        - ``runner`` (``"eplus"``), ``finished_utc`` (when the run ended,
          in UTC, as text) and ``peak_rss_bytes`` (the most memory your
          Python process has held since it started, in bytes, with the
          worker processes not counted; ``None`` where the system cannot
          say).

        A summary with exit code 3, or of a call that builds nothing
        (``dry_run=True``), holds these five keys only. When the tables
        were built, it also holds:

        - ``n_written``: how many participants this call wrote to the
          tables. After a resume (see Notes), that is fewer than the tables
          hold;
        - ``refused``: a list with one ``{"participant_id", "reason"}`` for
          each participant this run left out by design, because every one of
          their sessions was refused for a stated reason; the build record
          keeps those of every run of the build (``participants_refused``);
        - ``n_batches``: participants are written to the tables in
          *batches*, groups of five unless ``batch_size`` says otherwise,
          and this is how many batches the call had to write, or found
          written;
        - ``failed`` (an empty list), ``complete`` (``True``) and
          ``n_batches_pending`` (0). These three say that all went well.
          They differ only for a run that failed, where they are read from
          the error's ``outcome``.

    Raises
    ------
    TypeError
        If an option is not one of the command's (the message lists those
        it has), or its value is of the wrong kind: neither ``True`` nor
        ``False`` for an on/off option, a collection for an option that
        takes one value, or ``None`` for an option that has a default.
    riseup.run.CommandError
        If the run does not finish. Its ``exit_code`` says how:

        - 1: the run was refused, or it stopped before the end. The folder
          does not fit the layout; the index is missing or out of date; the
          tables already there were made from an index built again since;
          no session is usable; a participant named in ``participants``
          has no usable session; a session fits no single row of the
          participants file; a participant's processing failed; every
          participant was left out by design; or a build being resumed was
          started with other settings or other versions of the software.
        - 2: the options were refused. ``data_root`` is not a folder;
          ``min_block_s`` was left out, or given with ``backfill_sessions``;
          a value is not one the command
          accepts; an option that another one needs was left out
          (``with_features=True`` needs ``max_gap_days`` and
          ``cosinor_transform``); the ``eplus`` extra, which reads the
          files, is not installed (``reconcile_only`` and
          ``backfill_sessions`` do without it); ``"eda"`` or ``"bvp"`` is
          among the ``sensors``, as it is by default, and NeuroKit2 is not
          installed; or a script asks for several ``workers`` outside
          ``if __name__ == "__main__":`` (see Notes). Each is refused
          before anything is read or deleted.
        - 4: another run is writing the folder.
        - 6: the computer ran out of memory, while a participant was
          processed or while the tables were written, or a worker process
          ended without finishing, which most often has the same cause.
          The same call resumes the build.

        The error's message quotes the lines the command printed last,
        which say why (in the last case under 2 nothing ran, and the
        message says what to change). An error the command did not expect
        is raised as itself, not as a ``CommandError``:
        ``KeyboardInterrupt``, for one, when you interrupt the run.

    See Also
    --------
    - ``riseup.run.eplus_materialize.build``: the first step, which writes
      the index this function reads.
    - ``riseup.run.CommandError``: the error a run that does not finish
      raises, and what it carries.
    - ``riseup.preprocessing.read_canonical_tables``: read the tables this
      function writes.
    - ``riseup.run.e4.build``: the same for Empatica E4 recordings, with an
      example of a build from start to finish.

    Notes
    -----
    A build that stopped part of the way (the notebook was interrupted, a
    participant failed, the computer ran out of memory) is resumed by
    making the same call again, without ``overwrite``: the batches already
    written are kept, and the others are processed. Give the options as
    they were: a resume with other settings is refused, and so is one with
    another ``batch_size`` or with other participants (``participants``,
    ``limit``), since its batches would not be the ones already written and
    the build could end as finished without some of the participants. The
    refusal is a ``CommandError`` (exit code 1) naming each difference, and
    nothing is processed. Only ``workers`` may change.
    A build that holds no participant (it wrote no batch, or every
    participant it processed was refused) left nothing to mix with, and the
    next call starts it again with its own options and participants.

    Tables built for some participants only count as complete. A later
    call that asks for more people builds nothing and returns exit code 3;
    ``overwrite=True`` builds the tables again for the people it names.

    With ``workers`` above 1, each worker process starts by running your
    script again (on macOS and Windows, and on Linux from Python 3.14), so
    a script must make the call under ``if __name__ == "__main__":``; a
    call outside it is refused before anything runs. ``workers`` is 1
    unless you set it, so a plain call needs no such care, and neither
    does a notebook.

    Reading the files needs the ``eplus`` extra
    (``pip install "riseup[eplus]"``); without it, a call that would read
    them is refused at once, with exit code 2.

    Examples
    --------
    On a study's folder the call is ``eplus.build("my-study", min_block_s=60)``,
    with the study's own value and other options as needed, once
    ``riseup.run.eplus_materialize.build`` has indexed the folder. The demo
    datasets hold no EmbracePlus recordings, so a build cannot be shown
    from start to finish here; ``riseup.run.e4.build`` shows one, for
    another device. What can be shown is the first thing a build does,
    which is to check the folder. The example uses the demo dataset of
    Empatica E4 recordings. Make it first, in a terminal:

    ```bash
    python -m riseup.run.demo --data-root riseup-demo-sessions --kind sessions --participants 4
    ```

    Asked to process it as a folder of EmbracePlus recordings, the command
    lists what such a folder must hold, marks each requirement as met
    (``ok``) or not (``FAIL``), and refuses: there are no EmbracePlus files,
    and the participants file lacks two columns this device needs. The
    line marked ``WARN`` is a warning, not a failure: the index has not
    been built. Nothing is written. The call raises
    ``riseup.run.CommandError``, caught here to read its exit code:

    >>> from riseup.run import CommandError, eplus
    >>> try:
    ...     eplus.build("riseup-demo-sessions", min_block_s=60)
    ... except CommandError as error:
    ...     print("exit code:", error.exit_code)
    Checking riseup-demo-sessions against the Empatica EmbracePlus adapter: FAILS (2 problem(s))
      [ok  ] dataset_description.json: declares Acronym "demo_sessions", TabularFileFormat "parquet" and DeploymentRegime "episodic".
      [FAIL] recordings: no Avro file on Empatica's export layout: expected sourcedata/<site>/<study>/participant_data/<date>/<code>-<serial>/raw_data/v*/.
      [ok  ] participants file: 4 row(s), conformant.
      [FAIL] participants columns: this adapter needs participant_id, session_id, device_sn, timestamp; missing:
               - device_sn
               - timestamp
      [WARN] segment index: absent: not built. Build it with python -m riseup.run.eplus_materialize --data-root <folder> --gap-hours <hours> --join-tolerance-days <days> before processing.
    exit code: 1
    """
    return _entry.call('eplus', run, get_args, build_parser, {"data_root": data_root, **options})


def main(argv: list[str] | None = None) -> int:
    """Console entry point: parse ``argv`` and run. Returns the exit code.

    A stop (SIGTERM) unwinds cleanly, and a dataset another run is writing is
    refused with exit code 4 (``riseup.run._entry``).
    """
    return _entry.run_main('eplus', run, get_args, argv)


if __name__ == "__main__":
    raise SystemExit(main())
