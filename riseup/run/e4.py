#!/usr/bin/env python
"""
Preprocess an Empatica E4 root end to end: raw Empatica CSV -> the canonical tables.

**This script stops at the canonical tables.** It produces the representation of
the data and nothing downstream of it: no rolling
window, no circadian or descriptive features, no segmentation. Those are
*analysis products*, parameterised by a window configuration the analysis
chooses, and they live behind ``--with-features`` for when you want them.

    reconcile -> fetch() -> adapt() -> accelerometer pipeline -> CONFORMANCE GATE
        -> epochs @60s ------------> wearables/epochs/epoch_60s.parquet
        -> epochs @3600s -----------> wearables/epochs/epoch_3600s.parquet
        -> intervals (one row/night) -> wearables/intervals.parquet
        -> daily (one row/day) ------> wearables/daily.parquet

Deliberately the same shape as ``riseup.run.axivity``, because it is the same
pipeline: the accelerometer route is dataset-agnostic, and everything E4-specific
lives behind ``dataset="e4"`` in the adapter. Read the two side by side -- what
differs between them is exactly what differs between the devices, and nothing
more.

**Scope: ACC, TEMP, EDA and BVP.** Each runs at
its own native rate -- 32, 4, 4 and 64 Hz -- and the accelerometer owns the epoch
grid the other three are joined onto. ``TEMP`` is consumed twice: as the channel
the accelerometer pipeline bounds and averages, producing ``temp_avg``, and as
the temperature Kleckner's rule 3 judges EDA validity by, on the EDA axis. It is
**not** given to the autocalibration: it is skin temperature, and van Hees et
al. (2014) model the sensor's own (the adapter declares
``temperature_kind="skin"``).

Nocturnal PRV is produced too, on the per-night ``intervals`` rows -- it needed
no new table, because a night already has one. ``HR.csv`` is read by nothing
(vendor-derived), and **``IBI.csv`` is out of scope permanently**. SCR *events*,
an interval-grain table of their own, are not built.

**Cost.** The accelerometer route alone is quick. EDA adds ~1.1 s per hour of
signal and the BVP quality pass another ~1.1, so a full three-sensor build of a
cohort of days-long recordings takes **hours**. ``--no-bvp-quality``
removes about half of that (and with it PRV, which reuses the quality index);
``--sensors accelerometer`` removes all of it. PRV itself costs no second pass:
it reuses the beat train ``hr_avg`` was built from and the sleep windows staging
has already detected.

**A killed run resumes.** Participants are processed ``--batch-size`` at a time
and each batch is written as a shard, so a kill late in a long run costs one
batch rather than everything. Re-run *without* ``--overwrite`` to resume; a
finished store is still refused. The shards are folded back into the four single files
above when the run completes, so the finished layout does not depend on the
batch size -- see ``io/canonical.coalesce_canonical_table``.

**A refusal is recorded; a crash holds the store.** The batch loop is
``io/batch_run.run_batches``, shared with the Axivity and EmbracePlus runners. A
participant the adapter refuses by design (a daylight-saving fall-back) is named in
the output and in the reconciliation file, and the store still completes. A
participant that *crashes* leaves its whole batch unwritten and the store pending:
fix the cause and re-run without ``--overwrite`` to retry exactly those batches (if the fix
installs or changes riseup, scikit-digital-health or NeuroKit2, whose versions the build
records, the resume is refused: rebuild with ``--overwrite``).

Four things this script does that ``riseup.run.axivity`` has no need to
-------------------------------------------------------------------

1. **It reconciles ``sourcedata/`` against the supplied participants file, in
   both directions**, and writes the result next to the store. The file is the
   list of what to process: a folder it does not list is not processed (a
   study that excluded a session leaves it out), and a row with no folder is
   data that never arrived. A session with no row is never given a synthetic
   id.
2. **It gates on measured session duration**, counted from ``ACC.csv`` itself.
3. **It lowers autocalibration to ``min_hours=24``.** ``skdh``'s default is 72 h
   and an E4 records for about two days on one charge (the device's documented
   battery life), so the default would leave nearly every session uncalibrated.
   GGIR permits this at the cost of a less reliable sphere fit. ``skdh`` rounds
   the value up to a multiple of 12 hours (12 the least). The QC JSON says per
   session whether a fit was **applied** (``calibrated``); a fit ``skdh``
   attempted and rejected leaves the signal as recorded and reads
   ``calibrated: false``, ``calibration_rejected: true``, its coefficients under
   the session's ``calibration_rejected_fit``. So a session that was not
   calibrated is visible, and why. An applied fit's coefficients are under
   ``calibration_applied_fit``, where a degenerate one (every axis scaled far
   below 1) can be seen.
4. **It reads either of two layouts**, detected per root
   (``datasets/e4/fetch.detect_layout``): the generic
   ``sourcedata/sub-XX/ses-YY/wearable/`` a release lays out, where a recording
   is the pair of folder names, or the vendor export, where ``sourcedata/`` is
   keyed by a 7-digit Empatica export code and the participant comes from the
   study's own ``participants.parquet``. Either way ``list_subjects`` returns
   participant labels (``ABC_012``, ``0000-ZZZ_000``), so ``subject_id`` and
   ``participant_id`` are the same string here as they are on the Axivity pathway.

Also written, alongside the tables but not as one of them:

    <data-root>/wearables/qc/<participant_id>_qc_summary.json
        Per-*recording* QC: raw-signal plausibility, the resampling and
        temperature-alignment provenance, wear fraction, per-session
        calibration status, and the per-night QC bounds. ``io/canonical.qc_path``
        owns the path.

    <data-root>/wearables/qc/e4_session_reconciliation.json
        The session-level diagnostic described above. Not a canonical table --
        no schema, no gate -- and, like the QC summaries, only interpretable
        next to the store it describes.

    <data-root>/features/<config>/...                (only with --with-features)
        The derived tables, one directory per window configuration
        (``E60_L2_S1_enmo/``) -- ``io/features.py`` owns the layout. A feature
        shard is a canonical batch, written with the same plan, so a resumed
        run picks both stores up at the same place.

Usage:
    python -m riseup.run.e4 --data-root <root> --reconcile-only
    python -m riseup.run.e4 --data-root <root> --participants ABC_012 --overwrite
    python -m riseup.run.e4 --data-root <root> --overwrite
    python -m riseup.run.e4 --data-root <root> --overwrite --with-features --max-gap-days 0 --cosinor-transform log_mg_plus_1
"""

import argparse
import functools
import json
import sys
import typing as t
import warnings
from pathlib import Path

from riseup.run import _entry
from riseup.preprocessing import extract_canonical_tables
from riseup.preprocessing.datasets import get_root_check
from riseup.preprocessing.datasets.e4 import fetch as e4_fetch
from riseup.preprocessing import build_cost
from riseup.preprocessing.io import batch_run, canonical
from riseup.preprocessing.io import features as features_io
from riseup.preprocessing.io import qc_summary
from riseup.preprocessing.schema import (
    ALLOWED_EPOCH_LENGTHS_S,
    ALLOWED_RAW_ACC_EPOCH_LENGTHS_S,
)
from riseup.preprocessing.sensors import bvp as bvp_pipeline
from riseup.preprocessing.sensors import eda as eda_pipeline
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

#: E4 has no steps and no vendor HR on this path, so ENMO feeds both the daily
#: validity rule and (with --with-features) cosinor and NPAR -- the same choice
#: riseup.run.axivity makes, and for the same reason.
DEFAULT_SIGNAL_COLUMN = "enmo"

#: skdh's own default is 72 h. An E4 records for about two days on one charge,
#: so the default would fail nearly every session -- see this module's
#: docstring, point 3.
DEFAULT_CALIBRATION_MIN_HOURS = 24.0

#: Sessions shorter than this are excluded. **Not an arbitrary round number:
#: it is `skdh.sleep.Sleep`'s own `min_day_hours`,** which is 6.
#:
#: `Sleep` skips any day window holding less than `min_day_hours`, so a session
#: whose windows are all shorter has **no nightly row at all**. Such a session
#: is kept with `sleep_stage` `<NA>` and no night in `intervals`
#: (`staging.stage_sleep`).
#:
#: The gate only decides whether a session shorter than the sleep detector's
#: own minimum day enters the tables at all. A 5 h recording does yield valid
#: ENMO/MAD epochs, and this drops them: the conservative reading, not the only
#: defensible one.
DEFAULT_MIN_SESSION_HOURS = 6.0

#: Name of the reconciliation diagnostic inside the QC directory.
RECONCILIATION_NAME = "e4_session_reconciliation.json"


# --- discovery and reconciliation --------------------------------------------


def reconciliation_path(data_root: Path) -> Path:
    """Where the reconciliation diagnostic lands: inside the store's ``qc/`` directory.

    Inside ``wearables/`` for the reason every QC record is: it is only
    interpretable next to the tables it describes. Not a canonical table --
    passing it to ``write_canonical_tables`` would raise.
    """
    return canonical.qc_dir(data_root) / RECONCILIATION_NAME


def write_reconciliation(data_root: Path, report: dict) -> Path:
    """Persist the session reconciliation, both directions.

    Nothing here is suppressed for disclosure: a minimum-cell rule, where a
    dataset's terms set one, governs what is exported, not what is written
    beside the store.
    """
    path = reconciliation_path(data_root)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8", newline="\n")
    return path


def format_reconciliation(report: dict) -> str:
    """The end-of-run summary, as a block of lines.

    Both directions are named rather than netted into one "skipped" count: a
    directory the participants file does not list is not processed, and a row
    with no directory is data that never arrived. They call for
    different fixes, so they are never added together.
    """
    return "\n".join(
        [
            f"  session directories on disk     {report['n_session_dirs']:>5}",
            f"  rows in the participants file   {report['n_index_rows']:>5}",
            f"    reconciling (both present)    {len(report['matched']):>5}",
            f"    on disk, not listed           {len(report['sourcedata_only']):>5}"
            "   <- not in the participants file: not processed",
            f"    in the file, NO directory     {len(report['index_only']):>5}"
            "   <- expected data never arrived",
            f"    shorter than {report['min_session_hours']:g} h"
            f"{'':>15}{len(report['too_short']):>5}",
            f"  USABLE sessions                 {len(report['usable']):>5}"
            f"  across {report['n_participants_usable']} participants",
        ]
    )



# --- per participant ---------------------------------------------------------


def process_subject(
    data_root: Path,
    subject_id: str,
    *,
    sessions: list[str],
    index,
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
    """One participant, raw Empatica CSV to their share of every canonical table.

    ``participant_id`` **is** ``subject_id``: ``fetch.list_subjects`` returns
    participant labels rather than recordings (in the vendor layout, the export
    codes ``sourcedata/`` is keyed by), so
    the mapping happened in ``fetch`` where the study file could be read. The
    assembly is ``extract_canonical_tables``'; what is E4's here is the arguments.
    """
    return extract_canonical_tables(
        data_root,
        subject_id,
        participant_id=subject_id,
        dataset="e4",
        signal_column=signal_column,
        min_wear_fraction_per_hour=min_wear_fraction_per_hour,
        min_valid_hours_per_day=min_valid_hours_per_day,
        aggregate_to=aggregate_to,
        source=source,
        # The session gates travel WITH the fetch, not just with the listing:
        # selecting participants under one set of gates and processing them under
        # the adapter's defaults would put aborted sessions into the store. They were applied once, in run(), and are handed down
        # rather than re-measured per participant.
        fetch_kwargs={"sessions": sessions, "index": index, "progress": False},
        epoch_length_s=epoch_length_s,
        metrics=metrics,
        wear_method=wear_method,
        day_window=day_window,
        resample_hz=resample_hz,
        calibration_kwargs={"min_hours": calibration_min_hours},
        # EDA and BVP are epoched onto the grid the accelerometer produces and
        # left-joined onto it; see rawsignal.py's multi-rate contract.
        sensors=sensors,
        eda_kwargs=eda_kwargs,
        bvp_kwargs=bvp_kwargs,
        # The E4's thermopile reads SKIN temperature, so the accelerometer's wear
        # verdict is cross-checked against it. Declared here, not defaulted in the
        # package, because an Axivity's channel is the device's own temperature.
        # The counts land in the QC JSON; wear_flag itself is untouched.
        skin_temperature_range_c=skin_temperature_range_c,
    )


def qc_extra(subject: dict) -> dict:
    """The E4 facts the shared QC record has no key for.

    The adapter's own per-deployment sidecars (the temperature hold and each
    stream's end offset -- the visible fingerprint of the device's clock drift),
    which pipelines ran, and the sample-weighted modality roll-up whose
    per-session detail stays in ``sessions``. The detection parameters (SCR
    amplitude, Kleckner thresholds) live inside each session's report: run-level
    constants with no per-row slot.
    """
    provenance = subject["provenance"]
    return {
        "adapter_sessions": provenance["adapter_sessions"],
        "sensors": provenance["sensors"],
        "modalities": qc_summary.summarise_modalities(provenance["sessions"]),
    }


# --- orchestration -----------------------------------------------------------


def _process(participant: str, *, data_root: Path, **settings: t.Any) -> dict:
    """:func:`process_subject` for one participant, with the run's settings bound by ``functools.partial``.

    A module-level function, so a build on several cores can send it to its worker processes
    (``io/batch_run.run_batches``' ``workers``). ``process_subject`` is looked up when called, so a test can
    substitute it.
    """
    return process_subject(data_root, participant, **settings)


def run(args: argparse.Namespace) -> int:
    """Drive the whole run. Returns a process exit code."""
    # Before any I/O: a bad --batch-size would otherwise surface from inside
    # plan_shards, minutes of reconciliation later.
    if args.batch_size < 1:
        print(f"--batch-size must be >= 1, got {args.batch_size}", file=sys.stderr)
        return 2
    # --max-gap-days decides which windows exist and has no defensible default.
    # Required only alongside --with-features, so a plain
    # canonical-store run is unaffected.
    if args.with_features and args.max_gap_days is None:
        print(
            "--with-features requires --max-gap-days: the longest run of missing days a\n"
            "window may bridge. Cohort-specific, no default. E4's coverage blocks are\n"
            "session-defined, so 0 is the natural value for this cohort.",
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

    # The input gate before anything is read: every reason this root does not
    # fit the pathway, named at once, rather than one per crash.
    compliance = get_root_check("e4")(args.data_root)
    print(compliance.format())
    if not compliance.ok:
        return 1

    # The reconciliation runs first and unconditionally: it is what decides
    # which sessions exist to process, and a user who only wants to know the
    # state of the root should not have to start a twenty-minute pipeline.
    report = e4_fetch.session_report(
        args.data_root, min_session_hours=args.min_session_hours
    )
    print(f"\nSession reconciliation at {args.data_root}:")
    print(format_reconciliation(report))

    if args.reconcile_only:
        path = write_reconciliation(args.data_root, report)
        print(f"\n  wrote {path}\n  Nothing else was read or written.")
        return 0

    # Derived from the reconciliation already computed above rather than by
    # calling list_subjects(), which would re-measure every session.
    index = e4_fetch.read_session_index(args.data_root)
    # Recorded on the feature store's config.json as provenance, the way
    # riseup.run.axivity records the subject's zone: one value when every session
    # agrees, None when they do not (which is the case the sweep itself
    # handles per participant).
    zones = {z for z in index["timezone"] if z is not None}
    feature_timezone = zones.pop() if len(zones) == 1 else None
    usable = sorted(report["usable"])
    subjects = args.participants or sorted(
        set(index.loc[usable, "participant_id"].dropna().astype(str))
    )
    if not subjects:
        print(f"\nNo usable participant under {args.data_root}. Nothing to do.")
        return 1
    if args.limit is not None:
        subjects = subjects[: args.limit]

    # Needed before the guard, because which resolutions this run produces is
    # what decides which shard directories count as an interrupted run.
    aggregate_to = None if args.aggregate_to == NO_AGGREGATE else int(args.aggregate_to)
    resolutions = batch_run.epoch_resolutions(args.epoch_length_s, aggregate_to)

    resuming = batch_run.store_is_partial(args.data_root, resolutions)
    if (
        not resuming
        and batch_run.store_is_complete(args.data_root, args.epoch_length_s)
        and not args.overwrite
    ):
        print(
            f"\n{canonical.table_dir(args.data_root, 'epochs')} already holds a "
            f"{args.epoch_length_s}s epoch table. "
            + _entry.already_complete_words(args.data_root, subjects, recorded="participants", unrecorded=["--limit"])
        )
        return _entry.EXIT_ALREADY_COMPLETE

    # The store is dataset-level: one epoch table holding every participant.
    # Rebuilding it from a subset therefore *replaces* it with that subset -- a
    # store that looks like the whole dataset but is not is exactly the
    # "absence looks like data" failure this package keeps guarding against.
    if (args.participants or args.limit is not None) and args.overwrite:
        warnings.warn(
            f"the canonical store will be REPLACED by these {len(subjects)} "
            f"participant(s) only. The store is dataset-level; rerun without "
            "--participants/--limit to rebuild it whole.",
            UserWarning,
            stacklevel=1,
        )

    if args.dry_run:
        print(f"\n  would process {len(subjects)} participant(s):")
        print(f"    {', '.join(subjects)}")
        print(f"  would write to {canonical.wearables_dir(args.data_root)}")
        print("  Nothing was read or written.")
        return 0

    # Assembled once, here, rather than per participant: these are run-level
    # constants, and they are also exactly what lands in each QC file as the
    # provenance of the numbers beside them.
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
        # Nested, not flattened: `_process_session` pops `compute_prv` and splats
        # the rest into `bvp.epoch_session`, which takes `prv_kwargs` as one
        # argument and forwards it BOTH to `prv.summarise_episode` and to the QC
        # report's `parameters` block. So a threshold set here reaches the store's
        # own provenance with no extra wiring -- which is the whole point for a
        # value that has no per-row slot.
        "prv_kwargs": {
            "window_length_s": args.prv_window_length_s,
            # 0 means "no gate". `prv.summarise_episode` takes None for that, and
            # argparse cannot express None on a float flag.
            "min_window_quality": (
                args.prv_min_window_quality if args.prv_min_window_quality > 0 else None
            ),
        },
    }

    # One participant in memory at a time, and each batch written and dropped
    # before the next starts -- which is what makes a long run resumable.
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
            # The resolution actually swept -- `--aggregate-to`'s coarser table is
            # written to the store and never passed through the sweep.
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
            timezone=feature_timezone,
            # Provenance only: this runner has no --no-respect-sessions, so the
            # regime's guard is unreachable here.
            deployment_regime=canonical.dataset_deployment_regime(args.data_root),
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
        data_root=args.data_root,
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
        # One declared skin band, shared with Kleckner's rule 3.
        skin_temperature_range_c=tuple(args.eda_temperature_range_c),
        sessions=usable,
        index=index,
        signal_column=args.signal_column,
        aggregate_to=aggregate_to,
        min_wear_fraction_per_hour=args.min_wear_fraction_per_hour,
        min_valid_hours_per_day=args.min_valid_hours_per_day,
    )

    result = batch_run.run_batches(
        args.data_root,
        plan,
        process=process,
        epoch_length_s=args.epoch_length_s,
        aggregate_to=aggregate_to,
        overwrite=args.overwrite,
        command=_entry.command_line('e4'),
        build_settings=_entry.build_settings('e4', args),
        workers=args.workers,
        # Fewer at once beside the largest recordings, so a build fits in the memory free (build_cost).
        memory_bytes=(build_cost.memory_for_build(args.data_root, "e4", vars(args))
                      if args.workers > 1 else None),
        sweep=sweep,
        feature_slug=feature_slug,
        feature_config=feature_config,
        qc_extra=qc_extra,
        desc="Preprocessing E4 (batches)",
    )
    batch_run.print_result(result, args.data_root)
    _entry.report_batches(result)
    # A refusal is a decision about a participant the reconciliation counted as
    # usable, so it is recorded beside that count, for the run that wrote the file.
    report["participants_refused"] = [
        {"participant_id": participant, "reason": reason} for participant, reason in result.refused
    ]
    print(f"  reconciliation   -> {write_reconciliation(args.data_root, report)}")
    batch_run.report_participants_file(args.data_root)
    return result.exit_code


def build_parser() -> argparse.ArgumentParser:
    """The runner's command line, one definition: the dashboard composes from it too."""
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument("--data-root", type=_entry.dataset_root_path, required=True,
                   help="The dataset's folder (required): sourcedata/ holds the E4 exports.")
    p.add_argument(
        "--participants", nargs="*", default=None,
        help="Participant labels to process, e.g. ABC_012 0000-ZZZ_000. NOTE these are "
        "PARTICIPANT ids, the participants file's participant_id, never session ids "
        "(nor, in the vendor layout, the 7-digit export codes sourcedata/ is keyed by). "
        "Default: every participant with a usable session. Combining this with "
        "--overwrite replaces the dataset-level store with just these people (it warns). "
        + _entry.SUBSET_STORE_HELP,
    )
    p.add_argument(
        "--source", default=None,
        help="Provenance string stamped on every canonical row. Default: derived by the "
        "adapter as <Acronym>_<ManufacturersModelName>, e.g. 'mystudy_E4'. Pass a value "
        "only to override that.",
    )
    p.add_argument(
        "--min-session-hours", type=float, default=DEFAULT_MIN_SESSION_HOURS,
        help=f"Exclude sessions shorter than this, measured from ACC.csv itself. "
        f"Default {DEFAULT_MIN_SESSION_HOURS:g} = skdh's own Sleep(min_day_hours), the shortest day "
        "the sleep detector analyses: a shorter session would be kept with its movement epochs "
        "and no sleep detected. 0 disables the gate.",
    )
    p.add_argument(
        "--calibration-min-hours", type=float, default=DEFAULT_CALIBRATION_MIN_HOURS,
        help="Hours of data van Hees autocalibration needs before it will attempt a "
        "sphere fit; skdh rounds it up to a whole multiple of 12, with 12 the least. "
        f"Default {DEFAULT_CALIBRATION_MIN_HOURS:g} rather than skdh's 72, because Empatica "
        "sessions are often about two days long and 72 would leave most uncalibrated. A shorter "
        "recording gives a less reliable fit. The QC JSON's per-session 'calibrated' records "
        "whether a fit was applied; one attempted and rejected reads 'calibration_rejected'.",
    )
    p.add_argument(
        "--epoch-length-s", type=int, default=60,
        choices=list(ALLOWED_RAW_ACC_EPOCH_LENGTHS_S),
        help="Raw-accelerometer epoch resolution. Coarser resolutions are reached by "
             "aggregating afterwards (--aggregate-to), not by epoching the raw signal "
             "hourly, which would destroy the sub-minute structure ENMO/MAD summarise.",
    )
    p.add_argument(
        "--aggregate-to", default="3600",
        choices=[*[str(v) for v in ALLOWED_EPOCH_LENGTHS_S], NO_AGGREGATE],
        help="Also write a coarser epoch table, produced by tables/epochs.aggregate_epochs(): "
             "enmo, hr_avg and eda_scl_mean are averaged over worn minutes only; temp_avg, "
             "eda_valid_fraction and bvp_quality_mean over every minute; n_valid_minutes "
             "records the worn minutes and wear_flag is re-derived from them at "
             "--min-wear-fraction-per-hour, so an hourly table carries the hourly values the "
             "sweep reads from the finer one. 'off' writes only the raw-epoched resolution.",
    )
    p.add_argument(
        "--metrics", nargs="+", default=["enmo", "mad"], choices=["enmo", "mad"],
        help="Which epoch-level signal metrics to compute.",
    )
    eda_bvp = p.add_argument_group(
        "EDA and BVP",
        "The other two raw streams an E4 emits. Each runs at its OWN native rate "
        "(EDA 4 Hz, BVP 64 Hz) and is epoched onto the accelerometer's grid. "
        "Every threshold below is explicit "
        "because none of them has a defensible universal value.",
    )
    eda_bvp.add_argument(
        "--sensors", nargs="+", default=["accelerometer", "eda", "bvp"],
        choices=["accelerometer", "eda", "bvp"],
        help="Which sensor pipelines to run. 'accelerometer' is mandatory: it owns the "
             "epoch grid, wear_flag and sleep_stage. Dropping 'eda'/'bvp' leaves their "
             "columns null, which is honest but means the store cannot be told apart "
             "from one built on a device with no such sensor except via the QC file.",
    )
    eda_bvp.add_argument(
        "--scr-amplitude-min-us", type=float, default=eda_pipeline.decompose.DEFAULT_SCR_AMPLITUDE_MIN_US,
        help="Minimum SCR amplitude in microsiemens, ABSOLUTE. Note this is NOT "
             "NeuroKit's amplitude_min, which is relative to the largest response in "
             "the array passed and so makes the count depend on how the signal is chunked.",
    )
    eda_bvp.add_argument(
        "--min-eda-coverage", type=float, default=eda_pipeline.epoching.DEFAULT_MIN_EDA_COVERAGE,
        help="Fraction of an epoch's EDA samples that must be Kleckner-valid before "
             "eda_scl_mean is reported. Mirrors the temp_avg coverage rule.",
    )
    eda_bvp.add_argument(
        "--eda-range-us", nargs=2, type=float,
        default=list(eda_pipeline.quality.DEFAULT_EDA_RANGE_US), metavar=("LOW", "HIGH"),
        help="Kleckner rule 1. The published 0.05-60 microsiemens; some E4 papers raise "
             "the ceiling to 100.",
    )
    eda_bvp.add_argument(
        "--eda-max-slew", type=float, default=eda_pipeline.quality.DEFAULT_MAX_SLEW_US_PER_S,
        help="Kleckner rule 2, microsiemens/s. Rarely triggers at a 4 Hz sampling rate.",
    )
    eda_bvp.add_argument(
        "--eda-temperature-range-c", nargs=2, type=float,
        default=list(eda_pipeline.quality.DEFAULT_TEMPERATURE_RANGE_C), metavar=("LOW", "HIGH"),
        help="Kleckner rule 3: the range in which temperature implies the band is worn. "
             "Narrower than the temp_avg plausibility bound, which asks a different "
             "question (is this reading possible, not is it a wrist).",
    )
    eda_bvp.add_argument(
        "--eda-dilation-s", type=float, default=eda_pipeline.quality.DEFAULT_DILATION_S,
        help="Kleckner rule 4: seconds either side of a flagged span also treated as "
             "invalid.",
    )
    eda_bvp.add_argument(
        "--min-eda-segment-s", type=float, default=eda_pipeline.decompose.DEFAULT_MIN_SEGMENT_S,
        help="Shortest contiguous valid span that is decomposed at all. Below this the "
             "0.05 Hz phasic high-pass has not settled. Epochs covered by no analysable "
             "segment get a NULL SCR count, never a zero.",
    )
    eda_bvp.add_argument(
        "--eda-max-gap-s", type=float, default=eda_pipeline.decompose.DEFAULT_MAX_GAP_S,
        help="Longest interval in the time axis still counted as continuous. A wider one is a RECORDING HOLE, and a valid span is cut there so the 0.05 Hz phasic high-pass never filters across it and manufactures a step response out of nothing recorded. Omit for 1.5 sampling intervals -- any genuine discontinuity. Cannot change a cohort whose sessions are each one uninterrupted block, such as the E4's.",
    )
    eda_bvp.add_argument(
        "--hr-range-bpm", nargs=2, type=float,
        default=list(bvp_pipeline.beats.DEFAULT_HR_RANGE_BPM), metavar=("LOW", "HIGH"),
        help="Plausible instantaneous pulse rate, for hr_avg and nocturnal PRV alike: "
             "an interval implying a rate outside this is discarded rather than averaged "
             "into hr_avg, and becomes a gap in PRV's beat train. One bound governs both, "
             "and the PRV record in the QC JSON states it.",
    )
    eda_bvp.add_argument(
        "--no-bvp-quality", action="store_true",
        help="Skip the template-matching pulse-quality pass, leaving bvp_quality_mean "
             "null. It costs ~1.1 s per hour of 64 Hz signal against ~0.03 s/h for beat "
             "detection, so a smoke run wants this. While the PRV quality gate is on "
             "(--prv-min-window-quality above 0) it also leaves PRV empty: a window whose "
             "quality was never computed is rejected, so this gives NO PRV rather than "
             "inflated PRV.",
    )
    eda_bvp.add_argument(
        "--prv-window-length-s", type=int,
        default=bvp_pipeline.prv.DEFAULT_WINDOW_LENGTH_S,
        help="Length of the non-overlapping windows tiled across each sleep episode. "
             "RMSSD depends on it -- a 5-minute and a 2-minute RMSSD are different "
             "quantities sharing a name -- which is why the value used travels on the "
             "row as prv_window_length_s rather than only in this help text.",
    )
    eda_bvp.add_argument(
        "--prv-min-window-quality", type=float,
        default=bvp_pipeline.prv.DEFAULT_MIN_WINDOW_QUALITY,
        help="Minimum mean pulse quality before a window's PRV is kept. NOT a free "
             "parameter: a window's quality and its own RMSSD are strongly negatively "
             "correlated (bvp.prv.DEFAULT_MIN_WINDOW_QUALITY), "
             "so a loose gate INFLATES the index. "
             "Like the SCR threshold this has no per-row slot, so it is recorded in "
             "the QC JSON and two stores built with different values ARE NOT "
             "COMPARABLE. Pass 0 to disable the gate.",
    )
    eda_bvp.add_argument(
        "--no-prv", action="store_true",
        help="Skip the nocturnal PRV summary, leaving the seven prv_* columns on "
             "intervals null. PRV reuses the beat train hr_avg was built from and the "
             "sleep windows staging just detected, so it costs no second pass over the "
             "signal -- this is for isolating the rest of the pipeline, not for speed.",
    )
    p.add_argument(
        "--wear-method", default="accel_threshold", choices=["accel_threshold", "detach"],
        help="Non-wear backend. The default van Hees SD+range rule (as in GGIR) judges from "
        "movement alone and suits any device. 'detach' (Vert et al. 2022) also reads skin "
        "temperature, which the E4 records, and was built for such devices; its 26/30 C "
        "thresholds were set on another device (GENEActiv) and have not been checked on this one.",
    )
    p.add_argument(
        "--resample-hz", default="nominal",
        help="Grid frequency for the uniform-clock re-grid applied before calibration. "
        "'nominal' (default) uses the recording's own 32 Hz, which the reconstructed "
        "axis already sits on exactly, so the step is a no-op for E4; a number overrides "
        "it; 'off' disables it.",
    )
    p.add_argument(
        "--day-window-base", type=int, default=12,
        help="HDCZA day_window base: the hour (0-23) each 24-hour sleep-search window starts.",
    )
    p.add_argument(
        "--day-window-period", type=int, default=24,
        help="HDCZA day_window period, hours. Must be 24 (sleep_window.check_day_window): a "
        "shorter window leaves part of every day outside all windows, and is refused.",
    )
    p.add_argument(
        "--signal-column", default=DEFAULT_SIGNAL_COLUMN,
        help="Epoch column which --with-features sweeps. daily checks that it exists and reads hour/day "
        "validity from wear_flag (the pinned 'flag' wear rule), so the column cannot change daily.",
    )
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
        help="Participants processed before the canonical tables are written and the "
        "frames dropped. This is the RESUME granularity, not a memory knob: a killed run "
        "loses at most one batch, and a resume must use the value the run started with. "
        "The batches are written as shards and folded back into one file per table when "
        "the run completes, so the finished store looks the same whatever value you pass.",
    )
    _entry.add_workers_argument(p)
    p.add_argument("--overwrite", action="store_true", help="Rebuild even if the store exists.")
    p.add_argument(
        "--reconcile-only", action="store_true",
        help="Print and write the session reconciliation, then stop. Reads no signal.",
    )
    p.add_argument(
        "--dry-run", action="store_true",
        help="Report which participants would be processed, then stop.",
    )
    p.add_argument(
        "--limit", type=int, default=None,
        help="Process at most this many participants. A smoke test, not a sampling "
        "scheme -- it takes the first N in sorted order. " + _entry.SUBSET_STORE_HELP,
    )
    features = p.add_argument_group(
        "derived tables (off by default)",
        "Everything downstream of the canonical tables. Not preprocessing: these are "
        "analysis products, one set per window configuration.",
    )
    features.add_argument(
        "--with-features", action="store_true",
        help="Also sweep the epoch table into windowed circadian/descriptive features and "
        "their QC table, written to features/ at the dataset root.",
    )
    features.add_argument(
        "--window-length", type=int, default=1,
        help="Rolling-window length, in days ([1, 28]). Defaults to 1 rather than the "
        "package's 7-day standard because an E4 records for about two days on one "
        "charge and `complete_day_range` discards partial boundary days, so a single "
        "deployment leaves about one complete calendar day, and some sessions none: "
        "length=2 needs a session longer than the device usually records. "
        "A cohort-specific relaxation, not a change to the standard.",
    )
    features.add_argument("--window-step-size", type=int, default=1, help="Rolling-window stride, in days.")
    features.add_argument(
        "--max-gap-days", type=int, default=None,
        help="REQUIRED with --with-features, no default. Longest run of missing days a "
             "window may bridge; wider holes break the window rather than being swept "
             "across. E4's blocks are session-defined, so 0 is the natural value there.",
    )
    features.add_argument(
        "--min-valid-days-per-window", type=int, default=5,
        help="Valid days a window needs to pass circadian QC. NOTE sweep_windows rejects "
        "values below 5, so with E4's ~2-day sessions circadian features will not pass "
        "QC -- the descriptive ones still compute. Circadian analysis on E4 needs a "
        "cohort with longer deployments.",
    )
    features.add_argument(
        "--min-populated-profile-bins", type=int,
        default=classical.DEFAULT_MIN_POPULATED_PROFILE_BINS,
        help="Hour-of-day bins (of 24) the window's mean diurnal profile must populate to "
        "pass circadian QC. Default 16 = ceil(2/3 * 24), from GGIR's includecrit.part6.",
    )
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
    parser = build_parser()
    args = parser.parse_args(argv)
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
    return _entry.run_main('e4', run, get_args, argv)


if __name__ == "__main__":
    raise SystemExit(main())
