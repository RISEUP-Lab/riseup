#!/usr/bin/env python
"""Process a folder of Empatica E4 recordings into the canonical tables.

Compares the session folders under sourcedata/ with the participants file, and
reads the files the E4 wrote for each session the file lists that is long
enough (--min-session-hours): ACC.csv, TEMP.csv, EDA.csv and BVP.csv, as
--sensors asks. Only ACC.csv is needed: a session without one of the others is
processed without that signal. HR.csv and IBI.csv are not read: the pulse rate
and its variability are computed from BVP.csv.

Writes the canonical tables (epochs, coverage, intervals, daily) under
wearables/, with a quality record for each participant and the comparison in
wearables/qc/. A stopped run resumes when the same command is run again,
without --overwrite.

examples:
  # Compare the folders with the participants file; process no signal.
  python -m riseup.run.e4 --data-root my-study --reconcile-only

  # Build the canonical tables.
  python -m riseup.run.e4 --data-root my-study

  # The quickest build: movement alone, with skin conductance and pulse empty.
  python -m riseup.run.e4 --data-root my-study --sensors accelerometer
"""

# For developers (the docstring above is the command's --help description, shown as written):
#
# **This script stops at the canonical tables.** It produces the representation of
# the data and nothing downstream of it: no rolling window, no circadian or
# descriptive features, no segmentation. Those are *analysis products*,
# parameterised by a window configuration the analysis chooses, and they live
# behind ``--with-features`` for when you want them.
#
#     reconcile -> fetch() -> adapt() -> accelerometer pipeline -> CONFORMANCE GATE
#         -> epochs @60s ------------> wearables/epochs/epoch_60s.parquet
#         -> epochs @3600s -----------> wearables/epochs/epoch_3600s.parquet
#         -> coverage @60s, @3600s ---> wearables/coverage/coverage_<n>s.parquet
#         -> intervals (one row/night) -> wearables/intervals.parquet
#         -> daily (one row/day) ------> wearables/daily.parquet
#
# Deliberately the same shape as ``riseup.run.axivity``, because it is the same
# pipeline: the accelerometer route is dataset-agnostic, and everything E4-specific
# lives behind ``dataset="e4"`` in the adapter. Read the two side by side -- what
# differs between them is exactly what differs between the devices, and nothing
# more.
#
# **Scope: ACC, TEMP, EDA and BVP.** Each runs at its own native rate -- 32, 4, 4
# and 64 Hz -- and the accelerometer owns the epoch grid the other three are
# joined onto. ``TEMP`` is consumed twice: as the channel the accelerometer
# pipeline bounds (to 25-40 C, a skin sensor's plausible range) and averages,
# producing ``temp_avg``, and as the temperature Kleckner's rule 3 judges EDA
# validity by, on the EDA axis. It is **not** given to the autocalibration: it is
# skin temperature, and van Hees et al. (2014) model the sensor's own (the
# adapter declares ``temperature_kind="skin"``).
#
# Nocturnal PRV is produced too, on the per-night ``intervals`` rows -- it needed
# no new table, because a night already has one. ``HR.csv`` is read by nothing
# (the device's own derivation), and ``IBI.csv`` is out of scope. SCR *events*,
# an interval-grain table of their own, are not built.
#
# **Cost.** The accelerometer route alone is quick. EDA adds ~1.1 s per hour of
# signal and the BVP quality pass another ~1.1, so a full three-sensor build of a
# cohort of days-long recordings takes **hours**. ``--no-bvp-quality`` removes
# about half of that (and with it PRV, which reuses the quality index);
# ``--sensors accelerometer`` removes all of it. PRV itself costs no second pass:
# it reuses the beat train ``hr_avg`` was built from and the sleep windows staging
# has already detected.
#
# **A killed run resumes.** Participants are processed ``--batch-size`` at a time
# and each batch is written as a shard, so a kill late in a long run costs one
# batch rather than everything. Re-run *without* ``--overwrite`` to resume; a
# dataset folder whose build finished is still refused. The shards are folded back
# into the single files above when the run completes, so the finished layout does
# not depend on the batch size -- see ``io/canonical.coalesce_canonical_table``.
#
# **A refusal is recorded; a crash holds the build.** The batch loop is
# ``io/batch_run.run_batches``, shared with the Axivity and EmbracePlus runners. A
# participant the adapter refuses by design (a daylight-saving fall-back) is named
# in the output, in the reconciliation file and in the build record, and the build
# still completes. A participant that *crashes* leaves its whole batch unwritten
# and the build pending: fix the cause and re-run without ``--overwrite`` to retry
# exactly those batches (if the fix installs or changes riseup,
# scikit-digital-health or NeuroKit2, whose versions the build records, the resume
# is refused: rebuild with ``--overwrite``). Running out of memory is not a crash:
# the run stops there (exit 6), and the same command resumes it.
#
# Four things this script does that ``riseup.run.axivity`` has no need to
# -------------------------------------------------------------------
#
# 1. **It reconciles ``sourcedata/`` against the supplied participants file, in
#    both directions**, and writes the result next to the tables. The file is the
#    list of what to process: a folder it does not list is not processed (a study
#    that excluded a session leaves it out), and a row with no folder is data that
#    never arrived. A session with no row is never given a synthetic id.
# 2. **It gates on measured session duration**, counted from ``ACC.csv`` itself.
# 3. **It records each session's autocalibration.** An E4 records for about two
#    days on one charge (the device's documented battery life), so most sessions
#    hold less than the 72 hours the first fit reads
#    (``calibration.DEFAULT_MIN_HOURS``, the default of every raw-sensor command),
#    and ``calibration.calibrate`` fits such a session on all its data, provided
#    it holds at least 12 hours (``calibration.MIN_FIT_HOURS``), as van Hees et
#    al. (2014) do. The quality record says per session whether a fit was
#    **applied** (``calibrated``), and whether that fit met the target of an
#    error below 0.01 g and lower than before (``calibration_target_met``:
#    false for a last fit applied because it did not raise the error,
#    ``calibration.APPLY_FIT_ABOVE_TARGET``); a fit
#    attempted and rejected leaves the signal as recorded and reads
#    ``calibrated: false``, ``calibration_rejected: true``, its coefficients under
#    the session's ``calibration_rejected_fit`` and why under
#    ``calibration_rejected_reason``. So a session that was not calibrated is
#    visible, and why. An applied fit's coefficients are under
#    ``calibration_applied_fit``, and what the fit read and its error before and
#    after under ``calibration_fit_report``. The fit takes only the still periods
#    that read about 1 g (``calibration.GRAVITY_BAND_G``), so an axis stuck at the
#    top of the E4's range (1.984 g) stays out of it, and a fit with a gain further
#    than ``calibration.MAX_GAIN_DIFFERENCE`` from 1 is rejected.
# 4. **It reads either of two layouts**, detected per dataset folder
#    (``datasets/e4/fetch.detect_layout``): the generic
#    ``sourcedata/sub-XX/ses-YY/wearable/`` a release lays out, where a recording
#    is the pair of folder names, or Empatica's export, where ``sourcedata/`` is
#    keyed by an Empatica export code and the participant comes from the study's
#    own participants file. Either way ``list_subjects`` returns participant labels
#    (``ABC_012``, ``0000-ZZZ_000``), so ``subject_id`` and ``participant_id`` are
#    the same string here as they are with the Axivity adapter.
#
# Also written, alongside the tables but not as one of them:
#
#     <data-root>/wearables/qc/<participant_id>_qc_summary.json
#         The quality record, one per participant: raw-signal plausibility, the
#         resampling and temperature-alignment provenance, wear fraction,
#         per-session calibration status, and the per-night QC bounds.
#         ``io/canonical.qc_path`` owns the path.
#
#     <data-root>/wearables/qc/e4_session_reconciliation.json
#         The session-level diagnostic described above. Not a canonical table --
#         no schema, no gate -- and, like the quality records, only interpretable
#         next to the tables it describes.
#
#     <data-root>/features/<config>/...                (only with --with-features)
#         The derived tables, one directory per window configuration
#         (``E60_L2_S1_enmo/``) -- ``io/features.py`` owns the layout. A feature
#         shard is a canonical batch, written with the same plan, so a resumed run
#         picks both up at the same place.

import argparse
import functools
import json
import os
import sys
import typing as t
import warnings
from pathlib import Path

from riseup.run import _entry
from riseup.preprocessing import extract_canonical_tables
from riseup.preprocessing.datasets import get_root_check
from riseup.preprocessing.datasets.e4 import adapt as e4_adapt, compliance as e4_compliance, fetch as e4_fetch
from riseup.preprocessing import build_cost, timebase
from riseup.preprocessing.io import batch_run, canonical, paths, run_marker
from riseup.preprocessing.io import features as features_io
from riseup.preprocessing.io import qc_summary
from riseup.preprocessing.schema import (
    ALLOWED_EPOCH_LENGTHS_S,
    ALLOWED_RAW_ACC_EPOCH_LENGTHS_S,
)
from riseup.preprocessing.sensors import bvp as bvp_pipeline
from riseup.preprocessing.sensors import eda as eda_pipeline
from riseup.preprocessing.sensors.accelerometer import calibration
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

#: E4 has no steps and no vendor HR on this path, so ENMO feeds both the daily
#: validity rule and (with --with-features) cosinor and NPAR -- the same choice
#: riseup.run.axivity makes, and for the same reason.
DEFAULT_SIGNAL_COLUMN = "enmo"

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

#: The rate the E4 records skin conductance at (the adapter's declaration): a skin conductance setting no session
#: at that rate can use is refused when the command's options are read (``_entry.refuse_unbuildable``), as the
#: EmbracePlus command refuses one against its device's rates.
_EDA_RATES_HZ: tuple[float, ...] = (e4_adapt.RATES_HZ["EDA"],)


# --- discovery and reconciliation --------------------------------------------


def reconciliation_path(data_root: Path) -> Path:
    """Where the reconciliation diagnostic lands: inside the store's ``qc/`` directory.

    Inside ``wearables/`` for the reason every quality record is: it is only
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
    # Renamed into place whole: a file torn by a kill or a full disk would be kept as the build's count.
    paths.write_bytes(path, (json.dumps(report, indent=2, default=str) + "\n").encode("utf-8"), None)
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
    """The E4 facts the shared quality record has no key for.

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


def _unusable_participants(named: t.Sequence[str], report: dict, index: t.Any) -> list[tuple[str, str]]:
    """Each participant of ``named`` with no usable session, with why, in the order named.

    ``report`` is :func:`e4_fetch.session_report`'s (its ``matched``, ``usable`` and ``min_session_hours``);
    ``index`` the session index (:func:`e4_fetch.read_session_index`, a ``pandas.DataFrame``), one row per recording the
    participants file lists.
    """
    def people(labels) -> set[str]:
        return set(index.loc[list(labels), "participant_id"].dropna().astype(str))

    usable, on_disk = people(report["usable"]), people(report["matched"])
    listed = set(index["participant_id"].dropna().astype(str))
    out = []
    for who in dict.fromkeys(str(p) for p in named):
        if who in usable:
            continue
        if who in on_disk:
            why = f"every session of theirs is shorter than --min-session-hours ({report['min_session_hours']:g} h)"
        elif who in listed:
            why = "no session folder of theirs is under sourcedata/"
        else:
            why = "not in the participants file"
        out.append((who, why))
    return out


def run(args: argparse.Namespace) -> int:
    """Drive the whole run. Returns a process exit code."""
    # Before any I/O: a bad --batch-size would otherwise surface from inside
    # plan_shards, minutes of reconciliation later.
    if args.batch_size < 1:
        print(f"error: --batch-size: must be 1 or more, not {args.batch_size}", file=sys.stderr)
        return 2
    # --max-gap-days decides which windows exist and has no defensible default.
    # Required only alongside --with-features, so a plain
    # canonical-store run is unaffected.
    if args.with_features and args.max_gap_days is None:
        print(
            "error: --with-features: needs --max-gap-days, the longest run of missing days a window may bridge, "
            "which depends on the cohort and has no default. An E4 session is one block of coverage, so 0 is "
            "the natural value for this cohort.",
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
    missing = _entry.refuse_missing_folder(args.data_root)
    if missing is not None:
        return missing

    # The input gate before anything is read: every reason this root does not
    # fit the pathway, named at once, rather than one per crash.
    compliance = get_root_check("e4")(args.data_root, source=args.source)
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
        # A build's file holds its own count and refusals: into a folder that holds tables, the file is written only
        # as their build would have made it, from its record (batch_run.reconciliation_action). Under the folder's
        # run marker, as every write: a build may be running, and is then refused.
        root = Path(args.data_root)
        with run_marker.hold(root, command=_entry.command_line("e4")):
            path = reconciliation_path(root)
            action, recorded = batch_run.reconciliation_action(root, path)
            if action == batch_run.RECONCILE_KEEP:
                print("\n" + batch_run.kept_reconciliation(root, path))
            elif action == batch_run.RECONCILE_NONE:
                print("\n" + batch_run.unremade_reconciliation(path))
            elif action == batch_run.RECONCILE_REMAKE:
                if recorded["min_session_hours"] != args.min_session_hours:
                    report = e4_fetch.session_report(root, min_session_hours=recorded["min_session_hours"])
                    print(f"\nAt the build's --min-session-hours ({recorded['min_session_hours']:g} h):")
                    print(format_reconciliation(report))
                report[canonical.PARTICIPANTS_REFUSED] = recorded[canonical.PARTICIPANTS_REFUSED]
                finished, replaced = canonical.read_build_record(root).get("complete") is True, path.exists()
                print("\n" + batch_run.remade_reconciliation(write_reconciliation(root, report), recorded,
                                                             finished=finished, replaced=replaced))
            else:
                print(f"\n  wrote {write_reconciliation(root, report)}\n  Nothing else was read or written.")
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
    if args.participants:
        # Each participant named must have a session to process; one without is named and refused here, before
        # anything is written, never met later as a failed participant that leaves the build pending.
        unusable = _unusable_participants(args.participants, report, index)
        if unusable:
            print(
                f"\nREFUSED: --participants names {len(unusable)} participant(s) with no usable session, so there is "
                "nothing to process for them:\n  - " + "\n  - ".join(f"{who}: {why}" for who, why in unusable)
                + "\nA usable session is one whose folder is under sourcedata/, listed in the participants file, and at "
                f"least --min-session-hours ({args.min_session_hours:g} h) long; --reconcile-only counts them. Name "
                "participants by their participant_id, or leave --participants out to process everyone with one.",
                file=sys.stderr,
            )
            return 1
    subjects = args.participants or sorted(
        set(index.loc[usable, "participant_id"].dropna().astype(str))
    )
    if not subjects:
        print(f"\nNo usable participant in {args.data_root}. Nothing to do.")
        return 1
    if args.limit is not None:
        subjects = subjects[: args.limit]

    # Needed before the guard, because which resolutions this run produces is
    # what decides which shard directories count as an interrupted run.
    aggregate_to = aggregate_seconds(args.aggregate_to)
    resolutions = batch_run.epoch_resolutions(args.epoch_length_s, aggregate_to)

    build_settings = _entry.build_settings('e4', args, constants={
        **calibration.BUILD_SETTINGS, **_entry.device_settings(e4_compliance.PATHWAY, e4_adapt.TEMPERATURE_KIND)})
    if canonical.store_is_written(args.data_root, resolutions) and not args.overwrite:
        print(
            f"\n{canonical.table_dir(args.data_root, 'epochs')} already holds a "
            f"{args.epoch_length_s}s epoch table. "
            + _entry.already_complete_words(args.data_root, subjects, recorded="participants", unrecorded=["--limit"])
        )
        if not args.dry_run:
            _entry.close_written_build(args.data_root, resolutions, command=_entry.command_line('e4'),
                                       settings=build_settings, rates=batch_run.recorded_rates)
        return _entry.EXIT_ALREADY_COMPLETE

    # The store is dataset-level: one epoch table holding every participant.
    # Rebuilding it from a subset therefore *replaces* it with that subset -- a
    # store that looks like the whole dataset but is not is exactly the
    # "absence looks like data" failure this package keeps guarding against.
    if (args.participants or args.limit is not None) and args.overwrite:
        warnings.warn(
            f"the canonical tables will be REPLACED by these {len(subjects)} participant(s) alone. They hold "
            "the whole dataset folder: run again without --participants and --limit to build them for everyone.",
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
    # constants, and they are also exactly what lands in each quality record as the
    # provenance of the numbers beside them.
    sensors = tuple(args.sensors)
    # The skin conductance and pulse settings, from the options by one definition shared with the EmbracePlus
    # command and with the check of them before anything ran (_entry.eda_settings, _entry.bvp_settings).
    eda_kwargs = _entry.eda_settings(args)
    bvp_kwargs = _entry.bvp_settings(args)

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
        build_settings=build_settings,
        workers=args.workers,
        # Fewer at once beside the largest recordings, so a build fits in the memory free (build_cost).
        memory_bytes=(build_cost.memory_for_build(args.data_root, "e4", vars(args))
                      if args.workers > 1 else None),
        sweep=sweep,
        feature_slug=feature_slug,
        feature_config=feature_config,
        qc_extra=qc_extra,
        desc="Preprocessing E4 (batches)",
        subset_options=("--participants", "--limit"),
    )
    batch_run.print_result(result, args.data_root)
    _entry.report_batches(result)
    # A refusal is a decision about a participant the reconciliation counted as
    # usable, so it is recorded beside that count: the build's, in all its runs.
    report[canonical.PARTICIPANTS_REFUSED] = batch_run.build_refusals(Path(args.data_root), result)
    print(f"  reconciliation   -> {write_reconciliation(args.data_root, report)}")
    batch_run.report_participants_file(args.data_root)
    batch_run.report_clipped_recordings(result, args.data_root)
    return result.exit_code


def build_parser() -> argparse.ArgumentParser:
    """The runner's command line, one definition: the dashboard composes from it too."""
    p = argparse.ArgumentParser(
        description=_entry.help_description(__doc__, "e4"), formatter_class=_entry.CommandHelpFormatter
    )
    p.add_argument("--data-root", metavar="FOLDER", type=_entry.dataset_root_path, required=True,
                   help="The dataset folder (required), whose sourcedata/ holds the files the E4 wrote.")
    # Participant labels, never session ids, nor (in Empatica's export layout) the export codes sourcedata/ is
    # keyed by: participant_id is the label the participants file gives.
    p.add_argument(
        "--participants", metavar="ID", nargs="*", default=None,
        help="Process only these participants, by their participant_id in the participants file (not a session's "
        "name or an export code), such as sub-001 sub-002; by default every participant with a usable session. One "
        "with no usable session is refused by name, before anything is written. With --overwrite the tables are "
        "rebuilt for these participants only, and a warning says so. " + _entry.SUBSET_STORE_HELP,
    )
    p.add_argument(
        "--source", metavar="TEXT", default=None,
        help="The source written on every row; by default the study's Acronym and the device model, "
        "<Acronym>_E4, such as mystudy_E4.",
    )
    p.add_argument(
        "--min-session-hours", metavar="H", type=float, default=DEFAULT_MIN_SESSION_HOURS,
        help="Leave out sessions shorter than this many hours, measured by counting the samples in ACC.csv, so the "
        "check processes no signal. The default is the shortest day the sleep detector (scikit-digital-health) "
        "analyses: a shorter session would be kept with its movement epochs and no sleep detected. 0 switches the "
        "check off; below 0 is refused.",
    )
    # One default on every device (calibration.DEFAULT_MIN_HOURS); a session shorter than it, as most E4 sessions are,
    # is fitted on all its data: the notes for developers at the top of this module, point 3.
    p.add_argument(
        "--calibration-min-hours", metavar="H", type=float, default=calibration.DEFAULT_MIN_HOURS,
        help="The hours of data the accelerometer's calibration fits first, from the start of each session, rounded "
        "up to a whole multiple of 12, with 12 the least. The default is the method's (van Hees et al. 2014) and "
        "scikit-digital-health's. A session holding less than this, but at least 12 hours, as most E4 sessions do, "
        "is fitted on all its data; a session holding less than 12 hours is used as recorded. The quality record "
        "says for each session whether a fit was applied (calibrated) and met its target (calibration_target_met), "
        "or was tried and rejected (calibration_rejected).",
    )
    # Coarser lengths come from --aggregate-to, never from epoching the raw signal hourly, which would lose the
    # sub-minute structure enmo and mad summarise.
    p.add_argument(
        "--epoch-length-s", metavar="S", type=int, default=60,
        choices=list(ALLOWED_RAW_ACC_EPOCH_LENGTHS_S),
        help=f"The epoch length, in seconds: one of {', '.join(map(str, ALLOWED_RAW_ACC_EPOCH_LENGTHS_S))}. "
        "Longer epochs are written by --aggregate-to.",
    )
    # Written by tables/epochs.aggregate_epochs(), so an hourly table carries the hourly values the sweep reads
    # from the finer one.
    p.add_argument(
        "--aggregate-to", metavar="S", default="3600",
        choices=[*[str(v) for v in ALLOWED_EPOCH_LENGTHS_S], NO_AGGREGATE],
        help="Also write the epochs averaged to S seconds (one of "
        f"{', '.join(map(str, ALLOWED_EPOCH_LENGTHS_S))}, and longer than --epoch-length-s): enmo, hr_avg and "
        "eda_scl_mean are averaged over worn minutes only; temp_avg, eda_valid_fraction and bvp_quality_mean over "
        "every minute; n_valid_minutes counts the worn minutes and wear_flag is worked out again from them at "
        f"--min-wear-fraction-per-hour. '{NO_AGGREGATE}' writes no such table.",
    )
    p.add_argument(
        "--metrics", metavar="NAME", nargs="+", default=["enmo", "mad"], choices=["enmo", "mad"],
        help="The movement measures computed for each epoch: enmo, mad, or both.",
    )
    eda_bvp = p.add_argument_group(
        "skin conductance and pulse",
        "The other two signals. Each is processed at its own rate (skin conductance\n"
        "4 Hz, pulse 64 Hz) and summarised onto the accelerometer's epochs. The same\n"
        "options as python -m riseup.run.eplus.",
    )
    # A sensor left out leaves its columns null, which on its own cannot be told from a device with no such
    # sensor: the build record's sensors and the quality record say which.
    eda_bvp.add_argument(
        "--sensors", metavar="NAME", nargs="+", default=["accelerometer", "eda", "bvp"],
        choices=["accelerometer", "eda", "bvp"],
        help="The sensors to process, and so the files read: accelerometer (ACC.csv, with TEMP.csv), eda (EDA.csv, "
             "with TEMP.csv) and bvp (BVP.csv). accelerometer is required: it sets the epochs, wear and sleep. A "
             "sensor left out leaves its columns empty. eda and bvp need NeuroKit2, which the e4 extra installs "
             "(riseup[e4]).",
    )
    # Absolute, unlike NeuroKit2's amplitude_min, which is relative to the largest response in the array it is
    # given and so makes the count depend on how the signal is chunked (sensors/eda/decompose's docstring).
    eda_bvp.add_argument(
        "--scr-amplitude-min-us", metavar="X", type=float, default=eda_pipeline.decompose.DEFAULT_SCR_AMPLITUDE_MIN_US,
        help="The smallest skin-conductance response counted, in microsiemens.",
    )
    # The same coverage rule as temp_avg's.
    eda_bvp.add_argument(
        "--min-eda-coverage", metavar="F", type=float, default=eda_pipeline.epoching.DEFAULT_MIN_EDA_COVERAGE,
        help="The share of an epoch's skin-conductance samples that must be valid for eda_scl_mean to be "
             "reported.",
    )
    eda_bvp.add_argument(
        "--eda-range-us", nargs=2, type=float,
        default=list(eda_pipeline.quality.DEFAULT_EDA_RANGE_US), metavar=("LOW", "HIGH"),
        help="Plausible skin conductance, in microsiemens (Kleckner et al. 2018, rule 1).",
    )
    eda_bvp.add_argument(
        "--eda-max-slew", metavar="X", type=float, default=eda_pipeline.quality.DEFAULT_MAX_SLEW_US_PER_S,
        help="The largest plausible change in skin conductance, in microsiemens per second (rule 2). At the 4 Hz "
             "the E4 records skin conductance at, 10 is a change of more than 2.5 microsiemens between two "
             "neighbouring samples.",
    )
    # Narrower than temp_avg's 25-40 C bound, which asks a different question (is this a reading of the skin,
    # not is it a wrist).
    eda_bvp.add_argument(
        "--eda-temperature-range-c", nargs=2, type=float,
        default=list(eda_pipeline.quality.DEFAULT_TEMPERATURE_RANGE_C), metavar=("LOW", "HIGH"),
        help="Skin temperature that shows the band is worn, in degrees Celsius (rule 3). The quality record "
             "also compares the accelerometer's wear with this range; wear_flag is not changed by it.",
    )
    eda_bvp.add_argument(
        "--eda-dilation-s", metavar="S", type=float, default=eda_pipeline.quality.DEFAULT_DILATION_S,
        help="Seconds either side of an invalid stretch of skin conductance also treated as invalid (rule 4).",
    )
    eda_bvp.add_argument(
        "--min-eda-segment-s", metavar="S", type=float, default=eda_pipeline.decompose.DEFAULT_MIN_SEGMENT_S,
        help="The shortest valid stretch of skin conductance analysed for responses, in seconds. A shorter "
             "stretch is skipped, because the filter that finds responses needs about 20 seconds to settle, and an "
             "epoch no analysed stretch covers has an empty eda_scr_count, never 0. A stretch must hold at least "
             f"{eda_pipeline.decompose.PHASIC_HIGHPASS_MIN_SAMPLES} samples, the fewest that filter can process: "
             f"at the {_EDA_RATES_HZ[0]:g} Hz the E4 records skin conductance at, "
             f"{(eda_pipeline.decompose.PHASIC_HIGHPASS_MIN_SAMPLES - 1) / _EDA_RATES_HZ[0]:g} s or less is "
             "refused before anything runs.",
    )
    eda_bvp.add_argument(
        "--eda-max-gap-s", metavar="S", type=float, default=eda_pipeline.decompose.DEFAULT_MAX_GAP_S,
        help="The longest gap between skin-conductance samples still treated as continuous; by default 1.5 "
             "sampling intervals. A wider gap is a hole in the recording, and a valid stretch is cut there, so "
             "that the filter that finds responses never runs across it and makes a response out of nothing "
             "recorded. 0 or below, or below one sampling interval at the "
             f"{_EDA_RATES_HZ[0]:g} Hz the E4 records skin conductance at (so below {1 / _EDA_RATES_HZ[0]:g} s), "
             "is refused before anything runs. A gap counts as a hole only when it is more than "
             f"{timebase.GAP_TOLERANCE_MARGIN * 100:g} %% longer than the value, which holds a clock running a little "
             f"slow; a recording whose clock runs more than {timebase.GAP_TOLERANCE_MARGIN * 100:g} %% slow needs a "
             "value longer than one interval.",
    )
    eda_bvp.add_argument(
        "--hr-range-bpm", nargs=2, type=float,
        default=list(bvp_pipeline.beats.DEFAULT_HR_RANGE_BPM), metavar=("LOW", "HIGH"),
        help="Plausible pulse rate, in beats per minute, for hr_avg and night-time pulse-rate variability alike: "
             "a beat interval implying a rate outside it is left out of hr_avg and becomes a gap in the "
             "variability's beats. The quality record states it.",
    )
    # The quality pass costs ~1.1 s per hour of 64 Hz signal against ~0.03 s/h for beat detection. With the PRV
    # quality rule on, a window whose quality was never computed is rejected, so this gives no PRV rather than an
    # inflated one.
    eda_bvp.add_argument(
        "--no-bvp-quality", action="store_true",
        help="Skip the pulse-quality check, which takes most of the time the pulse needs, and leave "
             "bvp_quality_mean empty. While --prv-min-window-quality is above 0 it also leaves pulse-rate "
             "variability empty, since no window's quality is known.",
    )
    eda_bvp.add_argument(
        "--prv-window-length-s", metavar="S", type=int,
        default=bvp_pipeline.prv.DEFAULT_WINDOW_LENGTH_S,
        help="The window over which night-time pulse-rate variability is computed, in seconds. RMSSD depends on "
             "the window's length, so the length is written beside each night's values in intervals "
             "(prv_window_length_s).",
    )
    # Low pulse quality does not merely add noise to RMSSD, it inflates it -- artefactual beats read as
    # variability -- so a stricter gate lowers and tightens the RMSSD it reports
    # (bvp.prv.DEFAULT_MIN_WINDOW_QUALITY). Like the SCR threshold it has no per-row slot.
    eda_bvp.add_argument(
        "--prv-min-window-quality", metavar="F", type=float,
        default=bvp_pipeline.prv.DEFAULT_MIN_WINDOW_QUALITY,
        help="The mean pulse quality a window needs for its variability to be kept; 0 switches this rule off. "
             "Artefacts read as variability and raise a window's RMSSD, so tables built with different values are "
             "not comparable: the quality record keeps the value. Below 0 or above 1 is refused before anything "
             "runs.",
    )
    # PRV reuses the beat train hr_avg was built from and the sleep windows staging detected, so it costs no
    # second pass over the signal: this flag isolates the rest of the pipeline, it does not buy speed.
    eda_bvp.add_argument(
        "--no-prv", action="store_true",
        help="Skip night-time pulse-rate variability, leaving the seven prv_ columns of intervals empty. It "
             "saves little time: the variability reuses the beats found for hr_avg.",
    )
    p.add_argument(
        "--wear-method", metavar="NAME", default="accel_threshold", choices=["accel_threshold", "detach"],
        help="How non-wear is detected: accel_threshold (van Hees, from movement alone, as in GGIR; it suits any "
        "device) or detach (Vert et al. 2022, from movement and skin temperature, which this device records; its "
        "26 and 30 degree thresholds were set on another device, the GENEActiv). Under detach a session without "
        "temperature (no TEMP.csv, or an empty one) is set aside, named in a warning and in the quality record; "
        "the participant's other sessions are processed.",
    )
    # 'nominal' is the recording's own 32 Hz, which the reconstructed axis already sits on exactly, so the step
    # changes nothing on an E4 but drop a sample with an empty cell, as it would from any recording.
    p.add_argument(
        "--resample-hz", metavar="HZ", default="nominal",
        help="The sampling grid the accelerometer is aligned to before calibration: 'nominal', the E4's own 32 Hz, "
        "on which its samples already lie; a number, in Hz, above 0; or 'off'.",
    )
    p.add_argument(
        "--day-window-base", metavar="HOUR", type=int, default=12,
        help="The hour of day (0 to 23) at which each 24-hour search for sleep starts.",
    )
    # sleep_window.check_day_window: a shorter window leaves part of every day outside all windows.
    p.add_argument(
        "--day-window-period", metavar="HOURS", type=int, default=24,
        help="The length of each search for sleep, in hours. Must be 24.",
    )
    p.add_argument(
        "--signal-column", metavar="NAME", default=DEFAULT_SIGNAL_COLUMN,
        help="The epoch column --with-features sweeps.",
    )
    p.add_argument(
        "--min-wear-fraction-per-hour", metavar="F", type=float, default=DEFAULT_MIN_WEAR_FRACTION_PER_HOUR,
        help="The share of an hour that must be worn for the hour to count as worn in daily's n_valid_hours, "
        "and for an epoch of the --aggregate-to table to count as worn.",
    )
    p.add_argument(
        "--min-valid-hours-per-day", metavar="H", type=_entry.min_valid_hours_per_day,
        default=DEFAULT_MIN_VALID_HOURS_PER_DAY,
        help="Hours of wear (worn epochs times the epoch length) a day needs for daily's is_valid_day; GGIR's "
        "usual 16. A whole number from 1 to 24: daily keeps a row with no wear for each day between two "
        "sessions, which would count as valid at 0.",
    )
    # The batches are written as shards and folded back into one file per table when the run completes.
    p.add_argument(
        "--batch-size", metavar="N", type=int, default=5,
        help="Participants written together: a stopped run loses at most one batch, so this is how a run "
        "resumes, not how much memory it uses. A resumed run must use the value the run started with. The "
        "finished tables are the same whatever the value.",
    )
    _entry.add_workers_argument(p)
    p.add_argument("--overwrite", action="store_true",
                   help="Build the tables again, even though the folder already holds them.")
    p.add_argument(
        "--reconcile-only", action="store_true",
        help="Compare the session folders with the participants file, measure each session's length from its "
             "ACC.csv, print the comparison and write it to wearables/qc/, then stop; no signal is processed. Into "
             "a folder that already holds tables, the file is their build's: a finished build's is left as it is; "
             "for a build that has not finished, or that left no file, it is written as the build would write it, "
             "at its own settings and with the participants it refused. Refused while another run is writing the "
             "folder.",
    )
    p.add_argument(
        "--dry-run", action="store_true",
        help="Say who would be processed, then stop. On tables that already exist it stops earlier, with exit "
        "code 3, unless --overwrite is given.",
    )
    p.add_argument(
        "--limit", metavar="N", type=int, default=None,
        help="Process only this many participants, 1 or more, the first in sorted order: for a quick trial, not a "
        "sample. " + _entry.SUBSET_STORE_HELP,
    )
    features = p.add_argument_group("windowed features (off by default)")
    features.add_argument(
        "--with-features", action="store_true",
        help="Also compute windowed features into features/.",
    )
    # complete_day_range discards partial boundary days, so a single E4 session leaves about one complete
    # calendar day, and some none: a cohort-specific relaxation, not a change to the standard.
    features.add_argument(
        "--window-length", metavar="DAYS", type=int, default=1,
        help="The window length, in days, from 1 to 28. One day, where python -m riseup.run.windowing takes 7 by "
        "default, because an E4 records for about two days on one charge and only complete calendar days are "
        "kept, so a session leaves about one complete day, and some none.",
    )
    features.add_argument("--window-step-size", metavar="DAYS", type=int, default=1,
                          help="The step between windows, in days.")
    features.add_argument(
        "--max-gap-days", metavar="N", type=int, default=None,
        help="The longest run of missing days a window may span. Required with --with-features, with no "
             "default: it decides which windows exist. 0 lets no window span a missing day, and suits E4 "
             "sessions, each a block of coverage of its own.",
    )
    features.add_argument(
        "--min-valid-days-per-window", metavar="N", type=int, default=5,
        help="Valid days a window needs for its measures of the daily rhythm; never fewer than 5. With E4 "
        "sessions of about two days no window has that many, so those measures are left empty, and the "
        "descriptive features are still computed.",
    )
    # ceil(2/3 * 24), after GGIR's includecrit.part6 (windowing/classical.py says how the two differ).
    features.add_argument(
        "--min-populated-profile-bins", metavar="N", type=int,
        default=classical.DEFAULT_MIN_POPULATED_PROFILE_BINS,
        help="Hours of the day (of 24) a window's average daily profile must cover.",
    )
    # cosinor.TRANSFORM_SIGNALS says which unit each transform assumes.
    features.add_argument(
        "--cosinor-transform", metavar="NAME", default=None, choices=list(cosinor.TRANSFORMS),
        help="How the signal is transformed before the cosinor fit, and only for it: log_mg_plus_1 (GGIR's rule "
        "for enmo in g), log1p (for a count) or raw. Required with --with-features, with no default: it decides "
        "what the rhythm's values mean. Refused before any work when --signal-column does not have the unit it "
        "assumes.",
    )

    return p


def get_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse ``argv`` into the runner's arguments."""
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.limit is not None and args.limit < 1:
        parser.error(f"--limit: must be a whole number of participants, 1 or more, not {args.limit}")
    _entry.refuse_unbuildable(parser, args, eda_rates_hz=_EDA_RATES_HZ)
    _entry.resolve_resample_hz(parser, args)
    return args


def build(data_root: str | os.PathLike[str], **options: t.Any) -> dict[str, t.Any]:
    """Process a folder of Empatica E4 recordings into the canonical tables, from Python.

    This is the command ``python -m riseup.run.e4`` run from Python, for a
    notebook or a script that should not have to open a terminal to process
    a study. It does what the command does, in the same order. It checks
    that the dataset folder is laid out as the E4 adapter expects (the
    *adapter* is the code that knows the device's files). It compares the
    session folders under ``sourcedata/`` with the participants file (a
    *session* is one recording: one period over which a participant wore
    the device). It then turns each participant's raw signals into one row
    per minute (an *epoch*), detects non-wear and sleep, and writes the
    canonical tables (``epochs``, ``coverage``, ``intervals`` and
    ``daily``) under the folder's ``wearables/`` directory, with a record
    of the settings that built them. Everything the command prints is
    printed as it runs, and the call returns a summary of the run.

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
        the participants file, and the E4 recordings under ``sourcedata/``.
        It is the command's ``--data-root``.
    **options
        The command's options, as keyword arguments. Each has the name it
        has on the command line, without the leading dashes and with the
        other dashes as underscores, and the command's default:
        ``--epoch-length-s 30`` is ``epoch_length_s=30``. How a value is
        given depends on the option:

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
        ``python -m riseup.run.e4 --help`` lists them.

    Other Parameters
    ----------------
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
        usable session: one whose folder is listed in the participants
        file, and at least 6 hours long (``min_session_hours`` changes
        that). A participant named here who has no usable session is
        refused by name, before anything is written.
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
        - ``runner`` (``"e4"``), ``finished_utc`` (when the run ended, in
          UTC, as text) and ``peak_rss_bytes`` (the most memory your Python
          process has held since it started, in bytes, with the worker
          processes not counted; ``None`` where the system cannot say).

        A summary with exit code 3, or of a call that builds nothing
        (``dry_run=True``), holds these five keys only. When the tables
        were built, it also holds:

        - ``n_written``: how many participants this call wrote to the
          tables. After a resume (see Notes), that is fewer than the tables
          hold;
        - ``refused``: a list with one ``{"participant_id", "reason"}`` for
          each participant this run left out by design, such as one whose
          session spans the change from summer to winter time; the build
          record keeps those of every run of the build
          (``participants_refused``);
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
          does not fit the layout; no session is usable; a participant
          named in ``participants`` has no usable session; a participant's
          processing failed; every participant was left out by design; or a
          build being resumed was started with other settings or other
          versions of the software.
        - 2: the options were refused. ``data_root`` is not a folder; a
          value is not one the command accepts (``limit`` below 1, say); an
          option that another one needs was left out
          (``with_features=True`` needs ``max_gap_days`` and
          ``cosinor_transform``); ``"eda"`` or ``"bvp"`` is among the
          ``sensors``, as it is by default, and NeuroKit2 is not installed;
          or a script asks for several ``workers`` outside
          ``if __name__ == "__main__":`` (see Notes).
        - 4: another run is writing the folder.
        - 6: the computer ran out of memory, while a participant was
          processed or while the tables were written; or a worker process
          ended without finishing, which most often has the same cause. The
          participant's batch is not written, and what was written before
          is kept: the same call resumes the build (see Notes).

        The error's message quotes the lines the command printed last,
        which say why (in the last case under 2 nothing ran, and the
        message says what to change). An error the command did not expect
        is raised as itself, not as a ``CommandError``.

    KeyboardInterrupt
        If you interrupt the run (Ctrl-C, or a notebook's Stop). It first
        prints one line saying that it stopped and what to do; what was
        written is kept, and the same call resumes the build.

    See Also
    --------
    - ``riseup.run.CommandError``: the error a run that does not finish
      raises, and what it carries.
    - ``riseup.preprocessing.read_canonical_tables``: read the tables this
      function writes.
    - ``riseup.run.eplus.build``: the same for Empatica EmbracePlus
      recordings.
    - ``riseup.run.axivity.build``: the same for Axivity recordings.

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

    Examples
    --------
    The examples use a demo dataset that holds invented E4 recordings of
    four people, one 41-hour session each. Make it first, in a terminal:

    ```bash
    python -m riseup.run.demo --data-root riseup-demo-sessions --kind sessions --participants 4
    ```

    The build is made in a copy, so that the demo stays as it was. To keep
    the example quick and the copy small (about 100 MB), the copy leaves
    out three of the four people's recordings. It also leaves out
    ``wearables/``, where a build writes its tables, in case the demo has
    been processed already:

    >>> import shutil
    >>> shutil.copytree("riseup-demo-sessions", "my-e4.build",
    ...                 ignore=shutil.ignore_patterns("wearables", "sub-demo-00[234]"))
    'my-e4.build'

    Process the movement signal. (Without ``sensors``, skin conductance and
    pulse are processed too, which takes longer and needs the ``e4``
    extra.) The call prints what the command prints, shortened here. The
    folder check warns that three people in the participants file have no
    recordings, which is how the copy was made. On screen there are also
    progress bars, and a note that is expected with the default options: the
    hourly copy of ``epochs`` leaves ``mad`` empty, a measure of movement
    within each minute that has no meaning averaged over an hour.

    >>> from riseup.run import e4
    >>> outcome = e4.build("my-e4.build", sensors=["accelerometer"])
    Checking my-e4.build against the Empatica E4 adapter: passes
    …
    sub-demo-001: 2,460 epochs, …
    …
    Canonical tables in my-e4.build:
    …
    >>> outcome["exit_code"], outcome["n_written"], outcome["refused"]
    (0, 1, [])

    The tables are there to read, one row per minute of the 41 hours:

    >>> from riseup.preprocessing import read_canonical_tables
    >>> tables = read_canonical_tables("my-e4.build", epoch_length_s=60)
    >>> len(tables["epochs"])
    2460

    A second call finds the tables there and builds nothing. Its summary
    holds the exit code 3, and no ``n_written``:

    >>> again = e4.build("my-e4.build", sensors=["accelerometer"])
    Checking my-e4.build against the Empatica E4 adapter: passes
    …
    … already holds a 60s epoch table. Pass --overwrite to rebuild the tables. …
    >>> again["exit_code"]
    3

    To run the examples again, delete ``my-e4.build`` first: the copy is
    not made into a folder that exists.
    """
    return _entry.call('e4', run, get_args, build_parser, {"data_root": data_root, **options})


def main(argv: list[str] | None = None) -> int:
    """Console entry point: parse ``argv`` and run. Returns the exit code.

    A stop (SIGTERM) unwinds cleanly, and a dataset another run is writing is
    refused with exit code 4 (``riseup.run._entry``).
    """
    return _entry.run_main('e4', run, get_args, argv)


if __name__ == "__main__":
    raise SystemExit(main())
